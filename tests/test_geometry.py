"""
Unit tests for agent/geometry.py.

Suggested coverage:
  - fleet_speed(1)  == 1.0
  - fleet_speed(1000) ~= MAX_FLEET_SPEED
  - fleet_speed is monotonically non-decreasing in ships
  - segment_hits_sun: launch from (10,50) to (90,50) hits, from (10,10) to (90,10) misses
  - predict_planet_position for a static planet returns the same position
  - predict_planet_position for an orbiting planet rotates by angular_velocity * turns
  - intercept_angle converges within 3 iterations on a known orbit
"""
