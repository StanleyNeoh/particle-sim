#pragma once

#include <unordered_map>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <unordered_set>

#include "collision.h"
#include "io.h"  // Include the shared header for Vec2 and Particle

constexpr double kAbsTol = 1e-8;
constexpr double kRelTol = 1e-8;

class SimulationValidator {
    int num_particles;
    int square_size;
    int radius;

    double tile_size;
    int tiles_in_square;

    int step = 0;
    std::vector<Particle> previous_particles;

    std::vector<Particle> current_particles_ordered;
    std::vector<bool> seen_ids;
    std::vector<std::vector<Particle>> grid;

    // For output file stream
    std::ofstream viz_output;

public:
    SimulationValidator(int num_particles, int square_size, int radius)
        : num_particles(num_particles),
        square_size(square_size),
        radius(radius),
        tile_size(std::max(1, radius * 2)),
        tiles_in_square(std::max(1, static_cast<int>(std::ceil(static_cast<double>(square_size) / tile_size)))),
        step(0), 
        current_particles_ordered(num_particles),
        seen_ids(num_particles, false),
        grid(tiles_in_square * tiles_in_square)
    {}

    ~SimulationValidator() {
        if (viz_output.is_open()) viz_output.close();
    }

    // Initialize the first set of particles
    void initialize(const std::vector<Particle>& initial_particles) {
        if (static_cast<int>(initial_particles.size()) != num_particles) {
            throw std::invalid_argument("initialize: particle count mismatch");
        }
        previous_particles = initial_particles;
        // Optional viz of step 0
        if (viz_output.is_open()) {
            print_particles(0, viz_output, previous_particles);
        }
        step = 0;
    }

    // Print output for visualization
    void enable_viz_output(const std::string& filename) {
        if (viz_output.is_open()) viz_output.close();
        viz_output.open(filename, std::ios::out | std::ios::trunc);
        if (!viz_output.is_open()) {
            throw std::runtime_error("Failed to open viz output file");
        }
    }

    // Check the current step's particles vs. the previous step
    void validate_step(const std::vector<Particle>& current_particles) {
        if (static_cast<int>(current_particles.size()) != num_particles) {
            throw std::runtime_error("validate_step: particle count mismatch");
        }

        // Order current particles by id and validate uniqueness
        std::fill(seen_ids.begin(), seen_ids.end(), false);
        for (const auto& p : current_particles) {
            if (p.i < 0 || p.i >= num_particles) {
                throw std::runtime_error("validate_step: invalid particle index");
            }
            if (seen_ids[p.i]) {
                throw std::runtime_error("validate_step: duplicate particle index detected");
            }
            seen_ids[p.i] = true;
            current_particles_ordered[p.i] = p;
        }

        // Basic sanity checks and bounds (allow touching walls)
        for (const auto& p : current_particles_ordered) {
            if (!std::isfinite(p.loc.x) || !std::isfinite(p.loc.y) || !std::isfinite(p.vel.x) || !std::isfinite(p.vel.y)) {
                logParticle(p, "Non-finite value detected: ");
                throw std::runtime_error("validate_step: non-finite position/velocity");
            }
            if (is_wall_overlap(p.loc, square_size, radius)) {
                if (is_wall_collision(p.loc, p.vel, square_size, radius)) {
                    logParticle(p, "Definite wall collision detected: ");
                    throw std::runtime_error("validate_step: particle colliding with wall");
                }
            }
        }

        // Energy conservation (elastic collisions)
        double prevE = getEnergy(previous_particles);
        double currE = getEnergy(current_particles_ordered);
        if (exceedThreshold(currE, prevE)) {
            std::cerr << std::setprecision(12)
                    << "Energy discrepancy at step " << step + 1 << ": prev=" << prevE << ", curr=" << currE
                    << std::endl;
            throw std::runtime_error("validate_step: energy not conserved within tolerance");
        }

        const int n = tiles_in_square;

        // Reset grid cells
        for (auto& cell : grid) cell.clear();
        for (const auto& p : current_particles_ordered) {
            int pos = to_grid_pos(p.loc);
            grid[pos].push_back(p);
        }

        // Check for unhandled collisions in current state
        for (int gy = 0; gy < n; ++gy) {
            for (int gx = 0; gx < n; ++gx) {
                int base_idx = gy * n + gx;
                auto& cell = grid[base_idx];
                // Within-cell checks
                for (size_t i = 0; i < cell.size(); ++i) {
                    const Particle& p1 = cell[i];
                    for (size_t j = i + 1; j < cell.size(); ++j) {
                        const Particle& p2 = cell[j];
                        if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                            logParticle(p1, "Colliding particle 1: ");
                            logParticle(p2, "Colliding particle 2: ");
                            std::ostringstream oss;
                            oss << "Collision detected between particles " << p1.i << " and " << p2.i;
                            throw std::runtime_error(oss.str());
                        }
                    }
                    // Neighbor cells
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            int ngx = gx + dx, ngy = gy + dy;
                            if (ngx < 0 || ngy < 0 || ngx >= n || ngy >= n) continue;
                            auto& ncell = grid[ngy * n + ngx];
                            for (const auto& p2 : ncell) {
                                if (p2.i <= p1.i) continue; // avoid double checks
                                if (is_particle_collision(p1.loc, p1.vel, p2.loc, p2.vel, radius)) {
                                    logParticle(p1, "Colliding particle 1: ");
                                    logParticle(p2, "Colliding particle 2: ");
                                    std::ostringstream oss;
                                    oss << "Collision detected between particles " << p1.i << " and " << p2.i;
                                    throw std::runtime_error(oss.str());
                                }
                            }
                        }
                    }
                }
            }
        }

        // Optional viz output
        if (viz_output.is_open()) {
            print_particles(step + 1, viz_output, current_particles_ordered);
        }

        previous_particles = current_particles_ordered;
        step++;
    }


    bool exceedThreshold(double newValue, double oldValue) const {
        double diff = std::abs(newValue - oldValue);
        double tol = std::max(kAbsTol, kRelTol * std::max(std::abs(oldValue), 1.0));
        return diff > tol;
    }

    static void log(const char* format, ...) {
        va_list args;
        va_start(args, format);
        vprintf(format, args);
        va_end(args);
        printf("\n");
    };

    void logParticle(const Particle& p, const char* prefix) const {
        std::cerr << prefix << "i=" << p.i << " loc=(" << p.loc.x << "," << p.loc.y << ") vel=(" << p.vel.x
                << "," << p.vel.y << ")" << std::endl;
    }

    void logParticleGroup(const std::vector<Particle>& group, const char* prefix) const {
        std::cerr << prefix << " size=" << group.size() << std::endl;
        for (const auto& p : group) logParticle(p, "  ");
    }

    double getEnergy(const std::vector<Particle>& particles) const {
        double e = 0.0;
        for (const auto& p : particles) e += p.vel.x * p.vel.x + p.vel.y * p.vel.y;
        return e;
    }

    Vec2 getMomentum(const std::vector<Particle>& particles) const {
        Vec2 m{0.0, 0.0};
        for (const auto& p : particles) {
            m.x += p.vel.x;
            m.y += p.vel.y;
        }
        return m;
    }

    int to_grid_pos(Vec2 loc) const {
        int gx = std::clamp(static_cast<int>(loc.x / tile_size), 0, tiles_in_square - 1);
        int gy = std::clamp(static_cast<int>(loc.y / tile_size), 0, tiles_in_square - 1);
        return gy * tiles_in_square + gx;
    }

    void checkEnergyConservation(const std::vector<Particle>& prev, const std::vector<Particle>& curr) const {
        double e0 = getEnergy(prev);
        double e1 = getEnergy(curr);
        if (exceedThreshold(e1, e0)) {
            log("Energy discrepancy in group: prev=%lf, curr=%lf", e0, e1);
            throw std::runtime_error("Energy not conserved in group");
        }
    }

    void checkMomentumConservation(const std::vector<Particle>& prev, const std::vector<Particle>& curr, char wall_overlap) const {
        Vec2 m0 = getMomentum(prev);
        Vec2 m1 = getMomentum(curr);
        if ((wall_overlap & 0b0011) == 0) { // No left/right wall collision
            if (exceedThreshold(m1.x, m0.x)) {
                throw std::runtime_error("Momentum not conserved in group");
            }
        }
        if ((wall_overlap & 0b1100) == 0) { // No top/bottom wall collision
            if (exceedThreshold(m1.y, m0.y)) {
                throw std::runtime_error("Momentum not conserved in group");
            }
        }
    }

    char almost_collide_wall(Particle p) {
        // Use precise doubles, not truncated ints
        double new_x = p.loc.x + p.vel.x;
        double new_y = p.loc.y + p.vel.y;

        char walls = 0;
        if (new_x - radius <= 0) walls |= 0b0001; // left wall
        if (new_x + radius >= square_size) walls |= 0b0010; // right wall
        if (new_y - radius <= 0) walls |= 0b0100; // top wall
        if (new_y + radius >= square_size) walls |= 0b1000; // bottom wall
        return walls;
    }

    bool is_almost_collide_particle(Particle p, Particle q) {
        Vec2 p_next{p.loc.x + p.vel.x, p.loc.y + p.vel.y};
        Vec2 q_next{q.loc.x + q.vel.x, q.loc.y + q.vel.y};
        return is_particle_overlap(p_next, q_next, radius) &&
               is_particle_moving_closer(p.loc, p.vel, q.loc, q.vel);
    }

};
