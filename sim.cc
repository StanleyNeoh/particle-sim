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

    for (int i = 0; i < num_steps; i++) {
        // Translate
        for (int pi = 0; pi < num_p; pi++) {
            Particle& p = particles[pi];
            p.loc.x += p.vel.x;
            p.loc.y += p.vel.y;
        }

        bool had_unresolved = true;
        while (had_unresolved) {
            had_unresolved = false;
            // Collision resolution
            for (int pi = 0; pi < num_p; pi++) {
                Particle& p = particles[pi];
                if (is_wall_collision(p.loc, p.vel, square_size, radius)) {
                    resolve_wall_collision(p.loc, p.vel, square_size, radius);
                    had_unresolved = true;
                }
            }
            for (int pi = 0; pi < num_p; pi++) {
                Particle& p1 = particles[pi];
                for (int pj = pi + 1; pj < num_p; pj++) {
                    Particle& p2 = particles[pj];
                    if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                        resolve_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel);
                        had_unresolved = true;
                    }
                }
            }
        }

        #if CHECK == 1
            // Check final positions
            validator.validate_step(particles);
        #endif
    }
}
