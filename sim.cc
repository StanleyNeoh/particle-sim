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

inline void log(const char* format, ...) {
    #pragma omp critical
    {
        printf("[%d] ", omp_get_thread_num());
        va_list args;
        va_start(args, format);
        vprintf(format, args);
        va_end(args);
        printf("\n");
        std::cout.flush();
    }
};

struct PCell {
    std::vector<int> cell;
    omp_lock_t lock;

    PCell(int upper_size) {
        cell.reserve(upper_size);
        omp_init_lock(&lock);
    }

    ~PCell() {
        omp_destroy_lock(&lock);
    }

    bool contains(int p_index) const {
        auto it = std::find(cell.begin(), cell.end(), p_index);
        return it == cell.end();
    }

    void add(int p_index) {
        omp_set_lock(&lock);
        cell.push_back(p_index);
        omp_unset_lock(&lock);
    }

    void remove(int p_index) {
        omp_set_lock(&lock);
        auto it = std::find(cell.begin(), cell.end(), p_index);
        std::swap(*it, cell.back());
        cell.pop_back();
        omp_unset_lock(&lock);
    }

    inline void clear() {
        cell.clear();
    }

    inline int size() const {
        return cell.size();
    }

    int operator[](int i) const {
        return cell[i];
    }

    std::vector<int>::const_iterator begin() const {
        return cell.begin();
    }

    std::vector<int>::const_iterator end() const {
        return cell.end();
    }
};

struct PGrid {
    int n_rows;
    int n_cols;

    // No lookup_locks required.
    // Lookup write access happens on add / remove calls
    // Each particle will be called by exactly 1 thread only.
    // No concurrent access to same particle by multiple threads when add / remove calls.
    std::vector<int> lookup;
    std::vector<PCell> cells;

    PGrid(int n_cols, int n_rows, int n_particles): 
        n_rows(n_rows), n_cols(n_cols), lookup(n_particles, -1), cells(n_rows * n_cols, PCell(n_particles)) { }

    void empty() {
        for (auto& b: cells) b.clear();
    }

    void add(int r, int c, int p_index) {
        int i = r * n_cols + c;
        if (lookup[p_index] >= 0) {
            int pb = lookup[p_index];
            if (pb == i) return;
            cells[pb].remove(p_index);
        }
        cells[i].add(p_index);
        lookup[p_index] = i;
    }

    void remove(int p_index) {
        int pb = lookup[p_index];
        if (pb < 0) return;
        cells[pb].remove(p_index);
        lookup[p_index] = -1;
    }

    PCell& operator[](int i) {
        return cells[i];
    }

    PCell& get(int r, int c) {
        int i = r * n_cols + c;
        return cells[i];
    }

    int size() {
        int total = 0;
        for (auto& s: cells) {
            total += s.size();
        }
        return total;
    }
};

struct PManager {
    std::vector<omp_lock_t> particle_locks;

    PManager(int n_particles): particle_locks(n_particles) {
        for(auto& lock: particle_locks) {
            omp_init_lock(&lock);
        }
    }

    ~PManager() {
        for(auto& lock: particle_locks) {
            omp_destroy_lock(&lock);
        }
    }

    void single_lock(int i) {
        omp_set_lock(&particle_locks[i]);
    }

    void single_unlock(int i) {
        omp_unset_lock(&particle_locks[i]);
    }

    void pair_lock(int i, int j) {
        if (j < i) std::swap(i, j);
        omp_set_lock(&particle_locks[i]);
        omp_set_lock(&particle_locks[j]);
    }

    void pair_unlock(int i, int j) {
        if (j < i) std::swap(i, j);
        omp_unset_lock(&particle_locks[i]);
        omp_unset_lock(&particle_locks[j]);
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

    int n_rows = static_cast<int>(square_size / (width + 0.1));
    int n_cols = n_rows;
    double row_size = (double) square_size / n_rows;
    double col_size = row_size;

    PGrid grid(n_rows, n_cols, n_particles);
    PManager pmanager(n_particles);
    std::vector<int> life(n_particles, 0);

    for (int step = 0; step < n_steps; step++) {
        int threshold = 0;
        // Translate and organise particles to columns
        int pi;
        #pragma omp parallel for schedule(static) shared(particles, pmanager) private(pi)
        for (pi = 0; pi < n_particles; pi++) {
            auto& p = particles[pi];
            p.loc.x += p.vel.x;
            p.loc.y += p.vel.y;
            life[pi] = 0;

            int r_i = std::clamp(static_cast<int>(p.loc.y / row_size), 0, n_rows-1);
            int c_i = std::clamp(static_cast<int>(p.loc.x / col_size), 0, n_rows-1);
            grid.add(r_i, c_i, pi);
        }

        bool had_unresolved = true;
        while (had_unresolved) {
            had_unresolved = false;

            int r, c;
            #pragma omp parallel for shared(had_unresolved, particles, pmanager, threshold) private(r, c) collapse(2)
            for (r=0; r < n_rows; r++) {
                for (c=0; c < n_cols; c++) {
                    PCell& cell = grid.get(r, c);
                    for (int i = 0; i < cell.size(); i++) {
                        int p1i = cell[i];
                        Particle& p1 = particles[p1i];

                        // Within Cell
                        for (int j = i+1; j < cell.size(); j++) {
                            int p2i = cell[j];
                            Particle& p2 = particles[p2i];
                            if (
                                (life[p1i] >= threshold || life[p2i] >= threshold) &&
                                is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)
                            ) {
                                pmanager.pair_lock(p1i, p2i);
                                resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                                life[p1i] = threshold+1;
                                life[p2i] = threshold+1;
                                pmanager.pair_unlock(p1i, p2i);
                                had_unresolved = true;
                            }
                        }

                        if (r > 0) {
                            // With top left cell
                            if (c > 0) {
                                PCell& other_cell = grid.get(r-1, c-1);
                                for (int j = 0; j < other_cell.size(); j++) {
                                    int p2i = other_cell[j];
                                    Particle& p2 = particles[p2i];
                                    if (
                                        (life[p1i] >= threshold || life[p2i] >= threshold) &&
                                        is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)
                                    ) {
                                        pmanager.pair_lock(p1i, p2i);
                                        resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                                        life[p1i] = threshold+1;
                                        life[p2i] = threshold+1;
                                        pmanager.pair_unlock(p1i, p2i);
                                        had_unresolved = true;
                                    }
                                }
                            }

                            // With top cell
                            PCell& other_cell = grid.get(r-1, c);
                            for (int j = 0; j < other_cell.size(); j++) {
                                int p2i = other_cell[j];
                                Particle& p2 = particles[p2i];
                                if (
                                    (life[p1i] >= threshold || life[p2i] >= threshold) &&
                                    is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)
                                ) {
                                    pmanager.pair_lock(p1i, p2i);
                                    resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                                    life[p1i] = threshold+1;
                                    life[p2i] = threshold+1;
                                    pmanager.pair_unlock(p1i, p2i);
                                    had_unresolved = true;
                                }
                            }

                            // With top right cell
                            if (r > 0 && c < n_cols-1) {
                                PCell& other_cell = grid.get(r-1, c+1);
                                for (int j = 0; j < other_cell.size(); j++) {
                                    int p2i = other_cell[j];
                                    Particle& p2 = particles[p2i];
                                    if (
                                        (life[p1i] >= threshold || life[p2i] >= threshold) &&
                                        is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)
                                    ) {
                                        pmanager.pair_lock(p1i, p2i);
                                        resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                                        life[p1i] = threshold+1;
                                        life[p2i] = threshold+1;
                                        pmanager.pair_unlock(p1i, p2i);
                                        had_unresolved = true;
                                    }
                                }
                            }
                        }

                        // With left cell
                        if (c > 0) {
                            PCell& other_cell = grid.get(r, c-1);
                            for (int j = 0; j < other_cell.size(); j++) {
                                int p2i = other_cell[j];
                                Particle& p2 = particles[p2i];
                                if (
                                    (life[p1i] >= threshold || life[p2i] >= threshold) &&
                                    is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)
                                ) {
                                    pmanager.pair_lock(p1i, p2i);
                                    resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                                    life[p1i] = threshold+1;
                                    life[p2i] = threshold+1;
                                    pmanager.pair_unlock(p1i, p2i);
                                    had_unresolved = true;
                                }
                            }
                        }

                        if (life[p1i] >= threshold && is_wall_collision(p1.loc, p1.vel, square_size, radius)) {
                            pmanager.single_lock(p1i);
                            resolve_wall_collision(p1.loc, p1.vel, square_size, radius);
                            life[p1i] = threshold+1;
                            pmanager.single_unlock(p1i);
                            had_unresolved = true;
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
