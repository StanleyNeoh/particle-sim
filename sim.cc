#include <omp.h>

#include <cmath>
#include <fstream>
#include <vector>
#include <algorithm>
#include <unordered_map>

#include "collision.h"
#include "io.h"
#include "sim_validator.h"

#include <iostream>

int SQUARE_SIZE;
int N_PARTICLES;
int RADIUS;
int N_STEPS;
double WIDTH;

class PBuckets {
    public:
        std::vector<std::vector<int>> buckets;
        std::vector<omp_lock_t> locks;
        PBuckets(int size) {
            buckets.resize(size);
            locks.resize(size);
            for (auto& lock: locks) {
                omp_init_lock(&lock);
            }
        }

        ~PBuckets() {
            for (auto& lock: locks) {
                omp_destroy_lock(&lock);
            }
        }

        void empty() {
            for (auto& b: buckets) {
                b.clear();
            }
        }

        void add(int i, int value) {
            omp_set_lock(&locks[i]);
            buckets[i].push_back(value);
            omp_unset_lock(&locks[i]);
        }

        std::vector<int> operator[](int i) const {
            return buckets[i];
        }

        void print() {
            int n = buckets.size();
            for (int i = 0; i < n; i++) {
                printf("%d: ", i);
                for (auto x: buckets[i]) {
                    printf("%d, ", x);
                }
                printf("\n");
            }
        }

        void assert_empty() {
            int n = buckets.size();
            for (int i = 0; i < n; i++) {
                assert(buckets[i].size() == 0);
            }
        }

        void assert_unique() {
            int n = buckets.size();
            std::unordered_map<int, int> seen;
            for (int i = 0; i < n; i++) {
                for (int x: buckets[i]) {
                    if (seen.find(x) != seen.end()) {
                        printf("particle %d found in %d and %d\n", x, seen[x], i);
                        assert(false);
                    }
                    seen[x] = i;
                }
            }
        }

        void assert_complete(int l, int u) {
            int n = buckets.size();
            std::unordered_map<int, int> seen;
            for (int i = 0; i < n; i++) {
                for (int x: buckets[i]) {
                    seen[x] = i;
                }
            }
            for (int i = l; i <= u; i++) {
                if (seen.find(i) == seen.end()) {
                    printf("particle %d excluded\n", i);
                    assert(false);
                }
            }

        }
};

int main(int argc, char* argv[]) {
    // Read arguments and input file
    Params params{};
    std::vector<Particle> particles;
    read_args(argc, argv, params, particles);

    // Set number of threads
    omp_set_num_threads(params.param_threads);

#if CHECK == 1
    // Initialize collision checker
    SimulationValidator validator(params.param_particles, params.square_size, params.param_radius);
    // Initialize with starting positions
    validator.initialize(particles);
    // Uncomment the line below to enable visualization (makes program much slower)
    // validator.enable_viz_output("test.out");
#endif

    // TODO: this is the part where you simulate particle behavior.

    SQUARE_SIZE = params.square_size;
    N_PARTICLES = params.param_particles;
    RADIUS = params.param_radius;
    N_STEPS = params.param_steps;
    WIDTH = 2 * RADIUS;

    int n_cols = std::min(params.param_threads, static_cast<int>(SQUARE_SIZE / (2 * WIDTH + 0.1)));
    double col_size = (double) SQUARE_SIZE / n_cols;

    PBuckets cols(n_cols);
    PBuckets bnds(n_cols-1);
    int ind;

    for (int step = 0; step < N_STEPS; step++) {
        // Translate and organise particles to columns
        #pragma omp parallel for shared(particles, cols, bnds) private(ind)
        for (ind = 0; ind < N_PARTICLES; ind++) {
            auto& p = particles[ind];
            p.loc.x += p.vel.x;
            p.loc.y += p.vel.y;

            const int col_i = std::clamp(static_cast<int>(p.loc.x / col_size), 0, n_cols-1);
            const double l = col_size * col_i;
            const double r = col_size * (col_i+1);
            cols.add(col_i, ind);
            if (col_i > 0 && p.loc.x - l <= WIDTH) {
                bnds.add(col_i-1, ind);
            }
            if (col_i < n_cols-1 && r - p.loc.x <= WIDTH) {
                bnds.add(col_i, ind);
            }
        }

        // Sort columns by y
        #pragma omp parallel for
        for (auto& col: cols.buckets) {
            sort(col.begin(), col.end(), [particles](int i, int j) {
                return particles[i].loc.y < particles[j].loc.y;
            });
        }
        #pragma omp parallel for
        for (auto& bnd: bnds.buckets) {
            sort(bnd.begin(), bnd.end(), [particles](int i, int j) {
                return particles[i].loc.y < particles[j].loc.y;
            });
        }

        bool had_unresolved = true;
        while (had_unresolved) {
            had_unresolved = false;

            // Resolve collisions within column
            #pragma omp parallel for shared(had_unresolved)
            for (const auto& col: cols.buckets) {
                int col_len = col.size();
                for (int i = 0; i < col_len; i++) {
                    auto& p1 = particles[col[i]];
                    for (int j = i + 1; j < col_len; j++) {
                        auto& p2 = particles[col[j]];
                        if (p2.loc.y - p1.loc.y > WIDTH) break;
                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, RADIUS)) {
                            resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                            had_unresolved = true;
                        }
                    }

                    if (is_wall_collision(p1.loc, p1.vel, SQUARE_SIZE, RADIUS)) {
                        resolve_wall_collision(p1.loc, p1.vel, SQUARE_SIZE, RADIUS);
                        had_unresolved = true;
                    }
                }
            }

            // Resolve collision on boundries
            #pragma omp parallel for shared(had_unresolved)
            for (const auto& bnd: bnds.buckets) {
                int bnd_size = bnd.size();
                for (int i = 0; i < bnd_size; i++) {
                    auto& p1 = particles[bnd[i]];
                    for (int j = i + 1; j < bnd_size; j++) {
                        auto& p2 = particles[bnd[j]];
                        if (p2.loc.y - p1.loc.y > WIDTH) break;
                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, RADIUS)) {
                            resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                            had_unresolved = true;
                        }
                    }
                }
            }
        }
        bnds.empty();
        cols.empty();

        #if CHECK == 1
            // Check final positions
            validator.validate_step(particles);
        #endif
    }
}
