/* Scores many positions with Edax (GPL-3, compiled from its own source tree with -I<edax>/src).
 *   edax_batch <level> <workers> <in> <out> <eval.dat>
 * in : records of two uint64 (side to move, other side).   out: int8 score, int8 best move per record.
 * Score is the disc difference for the side to move. Used only to MEASURE play, never to train. */
#define main edax_main
#include "all.c"
#undef main
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <fcntl.h>

int main(int argc, char **argv) {
	if (argc < 6) return 2;
	const int level = atoi(argv[1]), workers = atoi(argv[2]);
	int fd = open(argv[3], O_RDONLY); struct stat st; fstat(fd, &st);
	const long n = st.st_size / 16;
	const uint64_t *in = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	signed char *out = mmap(NULL, 2 * n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	long *next = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	options.n_task = 1; options.hash_table_size = 14; options.verbosity = 0; options.eval_file = argv[5]; options.level = level;
	options_bound();
	edge_stability_init(); statistics_init(); eval_open(options.eval_file);
	for (int w = 0; w < workers; ++w) if (fork() == 0) {
		static alignas(64) Search search;
		search_init(&search); search.options.verbosity = 0; search_cleanup(&search); search.options.multipv_depth = 0; /* clearing the tables per position costs more than the search */
		for (;;) {
			long i = __atomic_fetch_add(next, 32, __ATOMIC_RELAXED);
			if (i >= n) break;
			for (long k = i; k < i + 32 && k < n; ++k) {
				alignas(16) Board b; int sign = 1;
				b.player = in[2 * k]; b.opponent = in[2 * k + 1];
				if (!get_moves(b.player, b.opponent)) {
					if (!get_moves(b.opponent, b.player)) {
						int d = bit_count(b.player) - bit_count(b.opponent), e = 64 - bit_count(b.player | b.opponent);
						out[2 * k] = d > 0 ? d + e : d < 0 ? d - e : 0; out[2 * k + 1] = 64; continue;
					}
					uint64_t t = b.player; b.player = b.opponent; b.opponent = t; sign = -1;
				}
				search_set_board(&search, &b, BLACK);
				search_set_level(&search, level, search.n_empties);
				search_set_move_time(&search, TIME_MAX);
				search_run(&search);
				out[2 * k] = sign * search.result->score; out[2 * k + 1] = sign > 0 ? search.result->move : 64;
			}
		}
		_exit(0);
	}
	int status, bad = 0; while (wait(&status) > 0) bad |= status;
	FILE *f = fopen(argv[4], "wb"); fwrite(out, 2, n, f); fclose(f);
	return bad ? 1 : 0;
}
