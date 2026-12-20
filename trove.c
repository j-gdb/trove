#define _GNU_SOURCE

#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "memlib.h"


#define MAX_CPUS 8 // this was set based on the benchmarks capped at 8

#define PAGE_SHIFT 12
#define PAGE_SIZE (1 << PAGE_SHIFT) //4096
#define PAGE_MASK (~(uintptr_t)(PAGE_SIZE - 1))

#define NUM_SIZE_CLASSES 18
#define MAX_SMALL_SIZE 2048
#define LINEAR_CLASS_MAX 64 // classes 0-7 are 8, 16, ..., 64
#define LUT_SHIFT 3 //lookup table has one entry per 8 bytes
#define LUT_ENTRIES (MAX_SMALL_SIZE >> LUT_SHIFT) //256

#define WARMUP_REFILLS 8 // slow-path calls per CPU in warm-up mode
#define BATCH_PAGES 16 // pages per mem_sbrk after warm-up

#define WARMUP_PAGES 4
#define WARMUP_REGION_SHIFT 9
#define WARMUP_REGION_SIZE (1 << WARMUP_REGION_SHIFT) //512
#define REGIONS_PER_PAGE (PAGE_SIZE / WARMUP_REGION_SIZE) //8
#define WARMUP_REGIONS (WARMUP_PAGES * REGIONS_PER_PAGE) //32

//page table metadata
#define MAX_HEAP_BYTES (256UL * 1024 * 1024)
#define MAX_PAGES (MAX_HEAP_BYTES >> PAGE_SHIFT)
#define INLINE_META_PAGES 1024
#define META_CHUNK_SHIFT 11
#define META_CHUNK_PAGES (1 << META_CHUNK_SHIFT) 
#define META_CHUNKS (MAX_PAGES >> META_CHUNK_SHIFT)

// special values of page_meta.size_class
#define CLASS_LARGE (-1)   // first page of a large allocation
#define CLASS_WARMUP (-3)   // shared warm up page (mixed classes)

// on a warm up page, owner_cpu holds WARMUP_OWNER_BASE - page index.
#define WARMUP_OWNER_BASE (-2)

// sizes of each size class
static const size_t size_table[NUM_SIZE_CLASSES] = {
	8, 16, 24, 32, 40, 48, 56, 64, // 8-byte steps
	96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 // roughly 1.5x steps
};

// The various number of pages we will be refulling once the warmup phase has ended based on the size class.
static const int pages_per_refill[NUM_SIZE_CLASSES] = {
	1, 1, 1, 1, 1, 1, 1, 1,
	1, 1, 1, 1, 1, 1, 2, 2, 4, 4
};

// A free data object
typedef struct free_node {
	struct free_node *next;
} free_node_t;

//per page CPU metadata
typedef struct page_meta {
	int8_t owner_cpu; // owning CPU, or warm-up page tag 
	int8_t size_class; // index of size class, or CLASS_LARGE or CLASS_WARMUP
} page_meta_t;

// cache line aligned* per CPU heap
typedef struct cpu_heap {
	free_node_t *freelists[NUM_SIZE_CLASSES];
	void *page_reserve; // untouched pages
	free_node_t *remote_free; // frees from other CPUs
	int refills; // count the number of times we did a refill to determine running length of program
} __attribute__((aligned(256))) cpu_heap_t;

//header at the start of every large allocation's first page
typedef struct large_header {
	size_t npages;
	struct large_header *next; // used only while on the free list
} large_header_t;

typedef struct global_state {
	pthread_mutex_t sbrk_lock;
	large_header_t *large_freelist;

	// Shared warm up pool. This pool avoid us having to make larger allocations for short running processes.
	// This avoids the hacky LRU solution used previously. Classes are mixed, so this is slower
	char *warmup_pages[WARMUP_PAGES]; // created on first use
	int warmup_next_region; // next unclaimed region
	int8_t warmup_owner[WARMUP_REGIONS];
	int8_t warmup_class[WARMUP_REGIONS];

	page_meta_t inline_meta[INLINE_META_PAGES];
} global_state_t;





static global_state_t *g_state;
static cpu_heap_t *cpu_heaps;
static page_meta_t *meta_chunks[META_CHUNKS];
static char *heap_base;
static int8_t class_lut[LUT_ENTRIES];

static __thread int t_cpu = -1; //this threads cpu
static __thread cpu_heap_t *t_heap; //this threads heap

static inline void thread_cpu_init(void) {
	if (__builtin_expect(t_cpu >= 0, 1)) {
		return;
    }

	int cpu = sched_getcpu();
	if (cpu < 0 || cpu >= MAX_CPUS) {
		cpu = 0; //not good
    }
	t_cpu = cpu;
	t_heap = &cpu_heaps[cpu];
}

static inline int heap_cpu(const cpu_heap_t *heap) {
	return (int)(heap - cpu_heaps);
}

// create our look up table, rather than having to manually write it out
static void build_class_lut(void) {
	int cls = 0;
	for (int i = 0; i < LUT_ENTRIES; i++) {
		size_t bucket_max = (size_t)(i + 1) << LUT_SHIFT;
		while (size_table[cls] < bucket_max) {
			cls++;
        }
		class_lut[i] = (int8_t) cls;
	}
}

//maps size requests to sizes we have
static inline int size_to_class(size_t size) {
	if (__builtin_expect(size <= LINEAR_CLASS_MAX, 1)) {
		return (int)((size - 1) >> LUT_SHIFT);
    }
	if (__builtin_expect(size > MAX_SMALL_SIZE, 0)) {
		return -1;
    }
	return class_lut[(size - 1) >> LUT_SHIFT];
}

static inline size_t page_index(const void *ptr) {
	return (size_t)((const char *)ptr - heap_base) >> PAGE_SHIFT;
}

// Metadata record for the page containing ptr
static inline page_meta_t *page_meta(const void *ptr) {
	size_t pg = page_index(ptr);

	if (__builtin_expect(pg < INLINE_META_PAGES, 1)) {
		return &g_state->inline_meta[pg];
    }
	return &meta_chunks[pg >> META_CHUNK_SHIFT][pg & (META_CHUNK_PAGES - 1)];
}

/*
 * Index into warmup_owner[] / warmup_class[] for an object on a shared
 * warm-up page whose metadata is meta.
 */
static inline int warmup_slot(const void *ptr, const page_meta_t *meta) {
	int page = WARMUP_OWNER_BASE - meta->owner_cpu;
	int region = (int)(((const char *)ptr - g_state->warmup_pages[page]) >> WARMUP_REGION_SHIFT);
	return page * REGIONS_PER_PAGE + region;
}

//Push count consecutive objects of class cls, starting at base, onto the heap's free list for that class.
static void push_objects(cpu_heap_t *heap, int cls, char *base, int count) {
	size_t size = size_table[cls];
	free_node_t *head = heap->freelists[cls];

	for (int i = 0; i < count; i++) {
		free_node_t *node = (free_node_t *)(base + (size_t)i * size);
		node->next = head;
		head = node;
	}
	heap->freelists[cls] = head;
}

// fill in metadata for pages in their respective data structures
static bool ensure_meta(size_t first, size_t last) {
	if (last < INLINE_META_PAGES)
		return true;
	if (last >= MAX_PAGES)
		return false;
	if (first < INLINE_META_PAGES)
		first = INLINE_META_PAGES;

	for (size_t c = first >> META_CHUNK_SHIFT;
	     c <= last >> META_CHUNK_SHIFT; c++) {
		if (meta_chunks[c]) {
			continue;
		}

		page_meta_t *chunk = mem_sbrk(PAGE_SIZE); // this is only called while we have the sbrk lock
		if (!chunk) {
			return false;
		}
		memset(chunk, 0, PAGE_SIZE);
		meta_chunks[c] = chunk;
	}
	return true;
}

// gets pages and fills metadata. Caller must already hold the sbrk lock
static char *sbrk_pages(size_t npages) {
	char *pages = mem_sbrk(npages * PAGE_SIZE);
	if (!pages) {
		return NULL;
    }

	size_t first = page_index(pages);
	if (!ensure_meta(first, first + npages - 1)) {
		return NULL;
    }
	return pages;
}

// Get a more untoched page, using either the CPUs local reserves
// or allocating new pages if needed.
static void *get_page(cpu_heap_t *heap) {
	void *page = heap->page_reserve;
	if (page) {
		heap->page_reserve = *(void **)page;
		return page;
	}

	int npages = (heap->refills < WARMUP_REFILLS) ? 1 : BATCH_PAGES;

	pthread_mutex_lock(&g_state->sbrk_lock);
	char *pages = sbrk_pages(npages);
	pthread_mutex_unlock(&g_state->sbrk_lock);

	if (!pages) {
		return NULL;
	}

	// add extra pages to the reserves (only really outside of warmup)
	for (int i = 1; i < npages; i++) {
		void *extra = pages + (size_t)i * PAGE_SIZE;
		*(void **)extra = heap->page_reserve;
		heap->page_reserve = extra;
	}
	return pages;
}

// Function from adam
// Return shared warm-up page idx, creating it on first use
static char *warmup_page(int idx) {
	char *page = __atomic_load_n(&g_state->warmup_pages[idx], __ATOMIC_ACQUIRE);
	if (page) {
		return page;
	}

	pthread_mutex_lock(&g_state->sbrk_lock);
	page = __atomic_load_n(&g_state->warmup_pages[idx], __ATOMIC_RELAXED);
	if (!page) {
		page = sbrk_pages(1);
		if (page) {
			page_meta_t *meta = page_meta(page);
			meta->owner_cpu  = (int8_t)(WARMUP_OWNER_BASE - idx);
			meta->size_class = CLASS_WARMUP;
			__atomic_store_n(&g_state->warmup_pages[idx], page, __ATOMIC_RELEASE);
		}
	}
	pthread_mutex_unlock(&g_state->sbrk_lock);
	return page;
}


// Function from adam
// Refill class cls from the shared warm-up pool.
// Claims enough 512 byte regions for at least one object, never crossing a page boundary. 
// Returns false if the pool is used up or its page cannot be created.
static bool refill_from_warmup(cpu_heap_t *heap, int cls) {
	size_t size = size_table[cls];
	int nregions = (int)((size + WARMUP_REGION_SIZE - 1) / WARMUP_REGION_SIZE);
	int nobjects = (int)((size_t)nregions * WARMUP_REGION_SIZE / size);

	int expected = __atomic_load_n(&g_state->warmup_next_region, __ATOMIC_RELAXED);
	int first;
	do {
		first = expected;
		int offset = first % REGIONS_PER_PAGE;
		if (offset + nregions > REGIONS_PER_PAGE){
			first += REGIONS_PER_PAGE - offset;
        }
		if (first + nregions > WARMUP_REGIONS) {
			return false;
        }
	} 
    while (!__atomic_compare_exchange_n(&g_state->warmup_next_region, &expected, first + nregions, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));

	char *page = warmup_page(first / REGIONS_PER_PAGE);
	if (!page)
		return false;

	for (int i = 0; i < nregions; i++) {
		g_state->warmup_owner[first + i] = (int8_t)heap_cpu(heap);
		g_state->warmup_class[first + i] = (int8_t)cls;
	}

	char *base = page + (first % REGIONS_PER_PAGE) * WARMUP_REGION_SIZE;
	push_objects(heap, cls, base, nobjects);
	return true;
}

// free another CPUs data
static void push_remote_free(cpu_heap_t *heap, free_node_t *node) {
	free_node_t *head = __atomic_load_n(&heap->remote_free, __ATOMIC_RELAXED);
	do {
		node->next = head;
	} 
	while (!__atomic_compare_exchange_n(&heap->remote_free, &head, node, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
}

// move every object in this heap's inbox back onto its class free list. Called only by the owning CPU.
static void drain_remote_frees(cpu_heap_t *heap) {
	free_node_t *node = __atomic_exchange_n(&heap->remote_free, NULL, __ATOMIC_ACQUIRE);

	while (node) {
		free_node_t *next = node->next;
		page_meta_t *meta = page_meta(node);
		int cls = meta->size_class;
		if (__builtin_expect(cls == CLASS_WARMUP, 0)) {
			cls = g_state->warmup_class[warmup_slot(node, meta)];
        }

		node->next = heap->freelists[cls];
		heap->freelists[cls] = node;
		node = next;
	}
}

// large allocations outside of our size classes. We find a page in our free list. Otherwise, malloc a new one.
static void *large_malloc(size_t size) {
	size_t npages = (size + sizeof(large_header_t) + PAGE_SIZE - 1) / PAGE_SIZE;
	large_header_t *blk = NULL;

	pthread_mutex_lock(&g_state->sbrk_lock);

	//check our free list for existing pages already to avoid another allocation
	for (large_header_t **pp = &g_state->large_freelist; *pp; pp = &(*pp)->next) {
		large_header_t *cand = *pp;
		if (cand->npages < npages) {
			continue;
        }

		if (cand->npages > npages + 1) {
			// keep the tail in the list still.
			large_header_t *rest = (large_header_t *) ((char *)cand + npages * PAGE_SIZE);
			page_meta(rest)->size_class = CLASS_LARGE;
			rest->npages = cand->npages - npages;
			rest->next = cand->next;
			*pp = rest;
		} 
        else {
			// close enough: take the whole block (at most one extra page).
			npages = cand->npages;
			*pp = cand->next;
		}
		blk = cand;
		break;
	}

	if (!blk) {
		blk = (large_header_t *)sbrk_pages(npages);
    }

	pthread_mutex_unlock(&g_state->sbrk_lock);

	//failed to allocate
	if (!blk) {
		return NULL;
    }

	page_meta(blk)->size_class = CLASS_LARGE;
	blk->npages = npages;
	blk->next = NULL;
	return blk + 1;
}

// Format up to npages fresh pages as class-cls objects.
static void refill_from_pages(cpu_heap_t *heap, int cls, int npages) {
	for (int i = 0; i < npages; i++) {
		void *page = get_page(heap);
		if (!page) {
			break;
		}
		// record page as owned by this heap's CPU and cut it into class-cls objects.
		page_meta_t *meta = page_meta(page);
		meta->owner_cpu  = (int8_t)heap_cpu(heap);
		meta->size_class = (int8_t)cls;

		push_objects(heap, cls, page, PAGE_SIZE / (int)size_table[cls]);
	}
}

// Allocates more pages for a size class if it runs out.
static __attribute__((noinline)) void *malloc_slow(cpu_heap_t *heap, int cls) {
	// neat optimization from adam. Warmup phase is faster, but allocates less memory
	// after that the program is considered "long enough" running that we give it more memory
	if (heap->refills < WARMUP_REFILLS) {
		if (!refill_from_warmup(heap, cls)) {
			refill_from_pages(heap, cls, 1);
		}
	} 
	else {
		refill_from_pages(heap, cls, pages_per_refill[cls]);
	}
	heap->refills++;

	free_node_t *node = heap->freelists[cls];
	if (__builtin_expect(node == NULL, 0)) {
		return NULL;
	}
	heap->freelists[cls] = node->next;
	return node;
}

// === public API ===

// setup the whole thing. Sets aside 1 block for metadata book keeping for the allocator
int mm_init(void) {
	if (dseg_lo != NULL && dseg_hi != NULL) {
		return 0;
    }

	if (mem_init() != 0){
		return -1;
    }

	heap_base = (char *) dseg_lo;
	build_class_lut();

	size_t heap_align = __alignof__(cpu_heap_t); // this variable exists basically just to keep our heap aligned to cache lines
	size_t state_bytes = (sizeof(global_state_t) + heap_align - 1) & ~(heap_align - 1); //neat trick to determine how much room the global state will take up
	size_t total = state_bytes + MAX_CPUS * sizeof(cpu_heap_t); //total amount of book keeping metadata we will need
	size_t alloc = (total + PAGE_SIZE - 1) & ~(size_t)(PAGE_SIZE - 1); //amount of memory we will need to allocate, rounded up to requrest only full pages.

	char *base = mem_sbrk(alloc);
	if (!base){
		return -1;
    }
	memset(base, 0, alloc);

    // create our metadata for state and cpu heaps
	g_state = (global_state_t *) base;
	cpu_heaps = (cpu_heap_t *)(base + state_bytes);
	pthread_mutex_init(&g_state->sbrk_lock, NULL); //lock for slow allocations
	return 0;
}

void *mm_malloc(size_t size) {
	if (__builtin_expect(size == 0, 0)) { //prevent issues of 0 size
        size = 1;
    }

	int cls = size_to_class(size);
	if (__builtin_expect(cls < 0, 0)) {
		return large_malloc(size);
    }

	thread_cpu_init();
	cpu_heap_t *heap = t_heap;

	// collect objects other CPUs freed for us
	if (__builtin_expect(__atomic_load_n(&heap->remote_free, __ATOMIC_RELAXED) != NULL, 0)) { //this check is very cheap so we do this first
		drain_remote_frees(heap);
    }

	free_node_t *node = heap->freelists[cls];
	if (__builtin_expect(node != NULL, 1)) {
		heap->freelists[cls] = node->next; // this is an array of linked lists basically
		return node;
	}
	return malloc_slow(heap, cls); // ok so we hit the slow path
}

void mm_free(void *ptr) {
	if (__builtin_expect(ptr == NULL, 0)) {
		return;
	}

	page_meta_t *meta = page_meta(ptr);
	int cls = meta->size_class;
	int owner = meta->owner_cpu;
	thread_cpu_init(); // im not sure if this still needs to be here, but it didn't work for one of the benchmarks without this.

	/// In the warmup phase, we have to share pages still, so we need the regions
	if (__builtin_expect(cls == CLASS_WARMUP, 0)) {
		int slot = warmup_slot(ptr, meta);
		owner = g_state->warmup_owner[slot];
		cls = g_state->warmup_class[slot];
	}

	// large free is outside size lists
	if (__builtin_expect(cls == CLASS_LARGE, 0)) {
		large_header_t *hdr = (large_header_t *)((uintptr_t)ptr & PAGE_MASK);

		pthread_mutex_lock(&g_state->sbrk_lock);
		hdr->next = g_state->large_freelist;
		g_state->large_freelist = hdr;
		pthread_mutex_unlock(&g_state->sbrk_lock);
		return;
	}

	free_node_t *node = ptr;

	if (__builtin_expect(owner != t_cpu, 0)) {
		push_remote_free(&cpu_heaps[owner], node);
		return;
	}

	node->next = t_heap->freelists[cls];
	t_heap->freelists[cls] = node;
}