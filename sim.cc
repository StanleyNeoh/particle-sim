#include <omp.h>

#include <cmath>
#include <fstream>
#include <vector>

#include "collision.h"
#include "io.h"
#include "sim_validator.h"

#include <iostream>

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

    // int num_threads = params.param_threads;
    int square_size = params.square_size;
    int num_p = params.param_particles;
    int radius = params.param_radius;
    int num_steps = params.param_steps;

    int n_col = square_size / (4 * radius + 1);
    double cell_size = (double) square_size / n_col;
    printf("ncol: %d, cellsize: %f, rad: %d\n", n_col, cell_size, radius);
    int pi, pj, col_i;

    for (int i = 0; i < num_steps; i++) {
        // Translate
        #pragma omp parallel for shared(particles) private(pi)
        for (pi = 0; pi < num_p; pi++) {
            Particle& p = particles[pi];
            p.loc.x += p.vel.x;
            p.loc.y += p.vel.y;
        }

        int times = 0;
        bool had_unresolved = true;
        while (had_unresolved) {
            times += 1;
            had_unresolved = false;

            // Collision resolution
            #pragma omp parallel for shared(particles) private(pi)
            for (pi = 0; pi < num_p; pi++) {
                Particle& p = particles[pi];
                if (is_wall_collision(p.loc, p.vel, square_size, radius)) {
                    resolve_wall_collision(p.loc, p.vel, square_size, radius);
                    had_unresolved = true;
                }
            }
            #pragma omp barrier

            #pragma omp parallel for shared(particles) private(col_i, pi, pj)
            for (col_i = 0; col_i < n_col; col_i++) {
                double l = cell_size * col_i;
                double r = cell_size * (col_i+1);
                for (pi = 0; pi < num_p; pi++) {
                    Particle& p1 = particles[pi];
                    bool p1_belong = (
                        (col_i == 0 && p1.loc.x < r) ||
                        (col_i == n_col-1 && p1.loc.x >= l) ||
                        (p1.loc.x >= l && p1.loc.x < r)
                    );
                    if (!p1_belong) continue;

                    for (pj = pi + 1; pj < num_p; pj++) {
                        Particle& p2 = particles[pj];
                        bool p2_belong = (
                            (col_i == 0 && p2.loc.x < r) ||
                            (col_i == n_col-1 && p2.loc.x >= l) ||
                            (p2.loc.x >= l && p2.loc.x < r)
                        );
                        if (!p2_belong) continue;

                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                            resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                            had_unresolved = true;
                        }
                    }
                }
            }
            #pragma omp barrier

            #pragma omp parallel for shared(particles) private(col_i, pi, pj)
            for (col_i = 1; col_i < n_col; col_i++) {
                double b = cell_size * col_i;
                for (pi = 0; pi < num_p; pi++) {
                    Particle& p1 = particles[pi];
                    if (abs(p1.loc.x - b) > radius + radius) continue;
                    for (pj = pi + 1; pj < num_p; pj++) {
                        Particle& p2 = particles[pj];
                        if (abs(p2.loc.x - b) > radius + radius) continue;

                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                            resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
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
