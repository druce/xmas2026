"""Keyframes for Shot-list.md in editorial order. Each key is (master seconds, center x, center y, width).
Positions and visible widths are fractions of the original still.
"""
MASTER_DURATION = 158.160
DURATION = 160.000  # Hold the end card in silence after the master ends.
END_CARD_IN = 153.700
END_CARD_FULL = 154.580
SKULL_IN = 142.960  # The initial consonant of “to rewrite”.
WRITE_IN, WRITE_LAND = 41.424, 42.350
READ_IN, READ_LAND = 43.345, 44.250
CARE_IN, CARE_LAND = 45.095, 47.500

# Each guide bends one move without bringing the camera to a stop.
# Keys are the start times of the moves. Values use the same crop coordinates.
CURVES = {
    116.245: (.470, .520, .92),  # Skaters to cable
    136.960: (.654, .476, .67),  # Workbench to faceplate
}

shots = [
    ('001-workshop-wide', [
        (0, .50, .50, 1), (13.613, .50, .50, .90)]),
    ('002-robot-salute', [
        (13.613, .50, .50, 1), (17.616, .54, .55, .76),
        (20.585, .54, .415, .73), (23.794, .54, .415, .73),
        (25.60, .605, .595, .64), (27.439, .69, .44, .62)]),
    ('003-memos', [
        (34.485, .50, .50, 1), (WRITE_IN, .305, .52, .61),
        (WRITE_LAND, .22, .525, .44), (READ_IN, .22, .525, .44),
        (READ_LAND, .425, .525, .44), (CARE_IN, .425, .525, .44),
        (CARE_LAND, .75, .50, .50)]),
    ('004-bridge', [
        (48.780, .50, .50, 1), (55.524, .50, .49, .96),
        (62.248, .52, .60, .62), (65.05, .70, .45, .60)]),
    # Fix the top and right edges throughout the pullback, then hold.
    ('005-bears', [
        (69.132, .725, .275, .55), (87.000, .50, .50, 1)]),
    # 06 · Off the payroll occupies all of verse 4.
    ('006-job-loss', [
        (89.988, .725, .455, .55), (96.942, .725, .455, .55),
        (101.276, .50, .50, 1)]),
    # 07 · Tap lesson and kick line.
    ('007-01-lesson', [
        (104.050, .50, .50, 1), (110.890, .55, .55, .90)]),
    ('007-02-kick-line', [
        (110.890, .50, .50, 1), (115.250, .45, .52, .90)]),
    # 08 · The string run takes us onto the ice.
    ('008-01-figure-eight', [
        (116.245, .50, .50, 1), (119.725, .57, .575, .72)]),
    ('008-02-unplugged', [
        (119.725, .50, .50, 1), (123.210, .48, .625, .75)]),
    ('008-03', [
        (123.210, .49, .484, .959), (125.825, .50, .50, 1)]),
    # 09 · Hold the lane through “Our jobs are on the shelf.”
    ('009-1', [
        (126.554, .25, .49, .47), (133.428, .25, .49, .47),
        (136.960, .50, .50, 1), (SKULL_IN, .69, .425, .60)]),
    ('009-2', [
        (SKULL_IN, .70, .38, .60), (144.10, .70, .38, .60),
        (146.10, .50, .50, 1)]),
    ('009-3', [
        (146.313, .50, .55, .72), (151.50, .50, .50, 1)]),
    ('010-holiday-card', [(END_CARD_IN, .50, .50, 1)]),
]
