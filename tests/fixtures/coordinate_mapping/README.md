# Coordinate mapping fixtures

CoordinateMapper tests construct camera matrices, distortion values,
homographies, pixel points, and A4 millimeter points in memory. The values are
synthetic and exist only to prove transformation order, validation, failure
atomicity, and error formulas.

No synthetic file in this directory is an accepted production calibration.
Real `camera_intrinsics.yaml` and `a4_highest_center.yaml` files are created
only from the final Raspberry Pi camera installation after the documented
quality gates pass.
