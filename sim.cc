#include <omp.h>

#include <cmath>
#include <fstream>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <cstdarg>

#include "collision.h"
#include "io.h"
#include "sim_validator.h"

#include <iostream>
struct PBucket {
    std::vector<int> bucket;
    omp_lock_t lock;

    PBucket() {
        omp_init_lock(&lock);
    }

    ~PBucket() {
        omp_destroy_lock(&lock);
    }

    bool contains(int particle) const {
        auto it = find(bucket.begin(), bucket.end(), particle);
        return it == bucket.end();
    }

    void add(int particle) {
        omp_set_lock(&lock);
        bucket.push_back(particle);
        omp_unset_lock(&lock);
    }

    void remove(int particle) {
        omp_set_lock(&lock);
        auto it = std::find(bucket.begin(), bucket.end(), particle);
        std::swap(*it, bucket.back());
        bucket.pop_back();
        omp_unset_lock(&lock);
    }

    void clear() {
        bucket.clear();
    }

    int size() const {
        return bucket.size();
    }

    int operator[](int i) const {
        return bucket[i];
    }
};

struct PBuckets {
    std::string name;
    std::vector<PBucket> buckets;

    // No lookup_locks required.
    // Lookup write access happens on add / remove calls
    // Each particle will be called by exactly 1 thread only.
    // No concurrent access to same particle by multiple threads when add / remove calls.
    std::vector<int> lookup;

    void log(const char* format, ...) {
        # pragma omp critical
        {
            printf("[%d: %s] ", omp_get_thread_num(), name.c_str());
            va_list args;
            va_start(args, format);
            vprintf(format, args);
            va_end(args);
            printf("\n");
            std::cout.flush();
        }
    };


    PBuckets(int n_items, int n_buckets, const std::string& name): name(name) {
        lookup = std::vector<int>(n_items, -1);
        buckets = std::vector<PBucket>(n_buckets, PBucket());
    }

    void empty() {
        for (auto& b: buckets) {
            b.clear();
        }
    }

    void add(int i, int particle) {
        if (lookup[particle] >= 0) {
            int pb = lookup[particle];
            if (pb == i) return;
            buckets[pb].remove(particle);
        }
        buckets[i].add(particle);
        lookup[particle] = i;
    }

    void remove(int particle) {
        int pb = lookup[particle];
        if (pb < 0) return;
        buckets[pb].remove(particle);
        lookup[particle] = -1;
    }

    PBucket operator[](int i) const {
        return buckets[i];
    }

    int size() {
        int total = 0;
        for (auto& s: buckets) {
            total += s.size();
        }
        return total;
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

    int square_size = params.square_size;
    int n_particles = params.param_particles;
    int radius = params.param_radius;
    int n_steps = params.param_steps;
    double width = 2 * radius;

    int n_cols = std::min(params.param_threads, static_cast<int>(square_size / (2 * width + 0.1)));
    double col_size = (double) square_size / n_cols;

    PBuckets cols(n_particles, n_cols, "cols");
    PBuckets bnds(n_particles, n_cols-1, "bnds");
    std::vector<int> inspect(n_particles, 0);

    int ind;
    for (int step = 0; step < n_steps; step++) {
        int threshold = 0;

        // Translate and organise particles to columns
        #pragma omp parallel for shared(particles, cols, bnds, inspect) private(ind)
        for (ind = 0; ind < n_particles; ind++) {
            auto& p = particles[ind];
            p.loc.x += p.vel.x;
            p.loc.y += p.vel.y;

            int col_i = std::clamp(static_cast<int>(p.loc.x / col_size), 0, n_cols-1);
            double l = col_size * col_i;
            double r = col_size * (col_i+1);
            inspect[ind] = threshold;
            cols.add(col_i, ind);
            if (col_i > 0 && p.loc.x - l <= width) {
                bnds.add(col_i-1, ind);
            } else if (col_i < n_cols-1 && r - p.loc.x <= width) {
                bnds.add(col_i, ind);
            } else {
                bnds.remove(ind);
            }
        }

        bool had_unresolved = true;
        while (had_unresolved) {
            had_unresolved = false;

            // Resolve collisions within column
            #pragma omp parallel for shared(had_unresolved, inspect)
            for (const auto& col: cols.buckets) {
                int n = col.size();
                for (int i1 = 0; i1 < n; i1++) {
                    int p1i = col[i1];
                    Particle& p1 = particles[p1i];
                    for (auto i2 = i1+1; i2 < n; i2++) {
                        int p2i = col[i2];
                        Particle& p2 = particles[p2i];
                        if (inspect[p1i] < threshold && inspect[p2i] < threshold) continue;
                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                            resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                            had_unresolved = true;
                            inspect[p1i] = threshold + 1;
                            inspect[p2i] = threshold + 1;
                        }
                    }

                    if (inspect[p1i] < threshold) continue;
                    if (is_wall_collision(p1.loc, p1.vel, square_size, radius)) {
                        resolve_wall_collision(p1.loc, p1.vel, square_size, radius);
                        had_unresolved = true;
                        inspect[p1i] = threshold + 1;
                    }
                }
            }

            // Resolve collision on boundries
            #pragma omp parallel for shared(had_unresolved)
            for (const auto& bnd: bnds.buckets) {
                int n = bnd.size();
                for (int i1 = 0; i1 < n; i1++) {
                    int p1i = bnd[i1];
                    Particle& p1 = particles[p1i];
                    for (int i2 = i1+1; i2 < n; i2++) {
                        int p2i = bnd[i2];
                        Particle& p2 = particles[p2i];
                        if (inspect[p1i] < threshold && inspect[p2i] < threshold) continue;
                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                            resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                            had_unresolved = true;
                            inspect[p1i] = threshold + 1;
                            inspect[p2i] = threshold + 1;
                        }
                    }
                }
            }

            threshold++;
        }

        #if CHECK == 1
            // Check final positions
            validator.validate_step(particles);
        #endif
    }
}
