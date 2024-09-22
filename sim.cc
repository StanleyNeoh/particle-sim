#include <omp.h>

#include <cmath>
#include <fstream>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <set>

#include "collision.h"
#include "io.h"
#include "sim_validator.h"

#include <iostream>

struct ParticleComp {
    bool operator()(const Particle* p1, const Particle* p2) const {
        if (p1 == p2) return false;
        if (p1->loc.y != p2->loc.y) {
            return p1->loc.y < p2->loc.y;
        }
        return p1->loc.x < p2->loc.x;
    };
};
using ParticleSet = std::set<Particle*, ParticleComp>;

class PBuckets {
    public:
        std::string name;
        std::unordered_map<Particle*, int> lookup;
        omp_lock_t lookup_lock;
        std::vector<ParticleSet> buckets;
        std::vector<omp_lock_t> bucket_locks;
        PBuckets(int size, const std::string& name): name(name) {
            buckets.resize(size);
            bucket_locks.resize(size);
            for (int i = 0; i < size; i++) {
                omp_init_lock(&bucket_locks[i]);
            }
            omp_init_lock(&lookup_lock);
        }

        ~PBuckets() {
            int n = bucket_locks.size();
            for (int i = 0; i < n; i++) {
                omp_destroy_lock(&bucket_locks[i]);
            }
            omp_destroy_lock(&lookup_lock);
        }


        void empty() {
            for (auto& b: buckets) {
                b.clear();
            }
        }

        void add(int i, Particle* ptr) {
            omp_set_lock(&lookup_lock);
            bool found = lookup.find(ptr) != lookup.end();
            omp_unset_lock(&lookup_lock);

            if (found) {
                int pb = lookup[ptr];
                if (pb == i) return;

                omp_set_lock(&bucket_locks[pb]);
                if (buckets[pb].find(ptr) != buckets[pb].end()) {
                    printf("[%d: %s] %p found in lookup. pb = %d, found and erasing from bucket.\n", omp_get_thread_num(), name.c_str(), (void*) ptr, pb);
                    buckets[pb].erase(ptr);
                } else {
                    printf("[%d: %s] %p found in lookup. pb = %d, but unable to find in bucket. This should not happen\n", omp_get_thread_num(), name.c_str(), (void*) ptr, pb);
                }
                omp_unset_lock(&bucket_locks[pb]);
            }

            omp_set_lock(&bucket_locks[i]);
            if (buckets[i].find(ptr) != buckets[i].end()) {
                printf("[%d: %s] Strange, %p already found in i = %d when adding. This should not happen\n", omp_get_thread_num(), name.c_str(), (void*) ptr, i);
            } else {
                printf("[%d: %s] %p not found in i = %d when adding. As expected\n", omp_get_thread_num(), name.c_str(), (void*) ptr, i);
                buckets[i].insert(ptr);
                printf("[%d: %s] Added %p to i = %d? %d\n", omp_get_thread_num(), name.c_str(), (void*) ptr, i, buckets[i].find(ptr) != buckets[i].end());
            }
            omp_unset_lock(&bucket_locks[i]);

            omp_set_lock(&lookup_lock);
                lookup[ptr] = i;
                printf("[%d: %s] Tagged %p to i = %d\n", omp_get_thread_num(), name.c_str(), (void*) ptr, i);
            omp_unset_lock(&lookup_lock);
        }

        void remove(Particle* ptr) {
            if (lookup.find(ptr) == lookup.end()) return;
            int pb = lookup[ptr];
            omp_set_lock(&bucket_locks[pb]);
                assert(buckets[pb].find(ptr) != buckets[pb].end());
                buckets[pb].erase(ptr);
                assert(buckets[pb].find(ptr) == buckets[pb].end());
            omp_unset_lock(&bucket_locks[pb]);

            omp_set_lock(&lookup_lock);
                lookup.erase(ptr);
                assert(lookup.find(ptr) == lookup.end());
            omp_unset_lock(&lookup_lock);
        }

        ParticleSet operator[](int i) const {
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

    PBuckets cols(n_cols, "cols");
    PBuckets bnds(n_cols-1, "bnds");
    printf("Made bucket %s\n", cols.name.c_str());
    printf("Col bucket: %p\n", (void*) &cols.buckets);
    printf("Col bucket lock: %p\n", (void*) &cols.bucket_locks);
    printf("Col lookup: %p\n", (void*) &cols.lookup);
    printf("Col lookup lock: %p\n", (void*) &cols.lookup_lock);

    printf("Made bucket %s\n", bnds.name.c_str());
    printf("Bnds bucket: %p\n", (void*) &bnds.buckets);
    printf("Bnds bucket lock: %p\n", (void*) &bnds.bucket_locks);
    printf("Bnds lookup: %p\n", (void*) &bnds.lookup);
    printf("Bnds lookup lock: %p\n", (void*) &bnds.lookup_lock);

    int ind;
    for (int step = 0; step < n_steps; step++) {
        // Translate and organise particles to columns
        printf("Before Size: %d\n", cols.size());
        #pragma omp parallel for shared(particles, cols, bnds) private(ind)
        for (ind = 0; ind < n_particles; ind++) {
            auto& p = particles[ind];
            printf("[%d] taking %p\n", omp_get_thread_num(), (void*) &p);
            p.loc.x += p.vel.x;
            p.loc.y += p.vel.y;

            const int col_i = std::clamp(static_cast<int>(p.loc.x / col_size), 0, n_cols-1);
            const double l = col_size * col_i;
            const double r = col_size * (col_i+1);
            cols.add(col_i, &p);
            if (col_i > 0 && p.loc.x - l <= width) {
                bnds.add(col_i-1, &p);
            } else if (col_i < n_cols-1 && r - p.loc.x <= width) {
                bnds.add(col_i, &p);
            } else {
                bnds.remove(&p);
            }
        }
        #pragma omp barrier
        printf("After Size: %d\n", cols.size());
        std::cout.flush();
        assert(cols.size() == n_particles);


        int c = 0;
        bool had_unresolved = true;
        while (had_unresolved) {
            had_unresolved = false;
            printf("Resolving %d\n", ++c);

            // Resolve collisions within column
            #pragma omp parallel for shared(had_unresolved)
            for (const auto& col: cols.buckets) {
                for (auto it1 = col.begin(); it1 != col.end(); it1++) {
                    Particle* p1 = *it1;
                    for (auto it2 = std::next(it1); it2 != col.end(); it2++) {
                        Particle* p2 = *it2;
                        if (p1->loc.y - p2->loc.y > width) break;
                        if (is_particle_collision(p1->loc, p1->vel, p2->loc, p2->vel, radius)) {
                            resolve_particle_collision(p1->loc, p1->vel, p2->loc, p2->vel);
                            had_unresolved = true;
                        }
                    }

                    if (is_wall_collision(p1->loc, p1->vel, square_size, radius)) {
                        resolve_wall_collision(p1->loc, p1->vel, square_size, radius);
                        had_unresolved = true;
                    }
                }
            }
            #pragma omp barrier

            // Resolve collision on boundries
            #pragma omp parallel for shared(had_unresolved)
            for (const auto& bnd: bnds.buckets) {
                for (auto it1 = bnd.begin(); it1 != bnd.end(); it1++) {
                    Particle* p1 = *it1;
                    for (auto it2 = std::next(it1); it2 != bnd.end(); it2++) {
                        Particle* p2 = *it2;
                        if (p2->loc.y - p1->loc.y > width) break;
                        if (is_particle_collision(p1->loc, p1->vel, p2->loc, p2->vel, radius)) {
                            resolve_particle_collision(p1->loc, p1->vel, p2->loc, p2->vel);
                            had_unresolved = true;
                        }
                    }
                }
            }
            #pragma omp barrier
        }

        #if CHECK == 1
            // Check final positions
            validator.validate_step(particles);
        #endif
    }
}
