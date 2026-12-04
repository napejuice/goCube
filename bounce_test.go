package main

import (
	"math"
	"testing"
)

// ndcBox projects the cube's corners and reports their on-screen extent.
// -1 and 1 are the edges of the window.
func ndcBox(rot mat4, ox, oy, aspect, scale float32) (minX, maxX, minY, maxY float32) {
	right, up, _ := cameraAxes()
	shift := [3]float32{
		right[0]*ox + up[0]*oy,
		right[1]*ox + up[1]*oy,
		right[2]*ox + up[2]*oy,
	}
	view := lookAt(cameraEye(), [3]float32{}, [3]float32{0, 1, 0})
	proj := perspective(cubeFovy, aspect, cubeNear, cubeFar)
	model := mul(translation(shift), mul(rot, scaling(scale)))
	mvp := mul(proj, mul(view, model))
	minX, minY = float32(math.Inf(1)), float32(math.Inf(1))
	maxX, maxY = float32(math.Inf(-1)), float32(math.Inf(-1))
	for _, c := range cubeCorners() {
		x := mvp[0]*c[0] + mvp[4]*c[1] + mvp[8]*c[2] + mvp[12]
		y := mvp[1]*c[0] + mvp[5]*c[1] + mvp[9]*c[2] + mvp[13]
		w := mvp[3]*c[0] + mvp[7]*c[1] + mvp[11]*c[2] + mvp[15]
		nx, ny := x/w, y/w
		minX, maxX = min(minX, nx), max(maxX, nx)
		minY, maxY = min(minY, ny), max(maxY, ny)
	}
	return
}

func TestLimitsSitOnTheWindowEdge(t *testing.T) {
	aspect := float32(1280) / 720
	const scale = 1
	rot := axisAngle([3]float32{0.2, 0.9, 0.3}, 1.1).mat()
	xMin, xMax, yMin, yMax := screenLimits(rot, scale, aspect, cameraDistance(), cubeFovy)

	cases := []struct {
		name    string
		ox, oy  float32
		edge    string
		want    float32
		measure func(minX, maxX, minY, maxY float32) float32
	}{
		// Window X grows to the right. Vulkan's Y grows downward, so the
		// top of the window is NDC y = -1 and the bottom is NDC y = 1.
		{"right", xMax, 0, "max x", 1, func(_, maxX, _, _ float32) float32 { return maxX }},
		{"left", xMin, 0, "min x", -1, func(minX, _, _, _ float32) float32 { return minX }},
		{"top", 0, yMax, "min y", -1, func(_, _, minY, _ float32) float32 { return minY }},
		{"bottom", 0, yMin, "max y", 1, func(_, _, _, maxY float32) float32 { return maxY }},
	}
	for _, tc := range cases {
		minX, maxX, minY, maxY := ndcBox(rot, tc.ox, tc.oy, aspect, scale)
		got := tc.measure(minX, maxX, minY, maxY)
		if math.Abs(float64(got-tc.want)) > 1e-4 {
			t.Errorf("%s: %s = %v, want %v (box %v %v %v %v)", tc.name, tc.edge, got, tc.want, minX, maxX, minY, maxY)
		}
		if minX < -1.001 || maxX > 1.001 || minY < -1.001 || maxY > 1.001 {
			t.Errorf("%s: cube crossed the window: x %v..%v y %v..%v", tc.name, minX, maxX, minY, maxY)
		}
	}
}

func TestDriftStaysOnScreen(t *testing.T) {
	aspect := float32(4) / 3
	orient := quat{w: 1}
	pos := [2]float32{}
	vel := [2]float32{0.7, 0.5}
	spin := [3]float32{0.4, 1.2, -0.3}
	flipsX, flipsY := 0, 0
	const dt = 0.016
	for step := 0; step < 800; step++ {
		orient = qnorm(qmul(axisAngle(spin, 1.5*dt), orient))
		pos[0] += vel[0] * dt
		pos[1] += vel[1] * dt
		rot := orient.mat()
		xMin, xMax, yMin, yMax := screenLimits(rot, 1, aspect, cameraDistance(), cubeFovy)
		if pos[0] < xMin {
			pos[0] = xMin
			if vel[0] < 0 {
				vel[0] = -vel[0]
				flipsX++
			}
		} else if pos[0] > xMax {
			pos[0] = xMax
			if vel[0] > 0 {
				vel[0] = -vel[0]
				flipsX++
			}
		}
		if pos[1] < yMin {
			pos[1] = yMin
			if vel[1] < 0 {
				vel[1] = -vel[1]
				flipsY++
			}
		} else if pos[1] > yMax {
			pos[1] = yMax
			if vel[1] > 0 {
				vel[1] = -vel[1]
				flipsY++
			}
		}
		minX, maxX, minY, maxY := ndcBox(rot, pos[0], pos[1], aspect, 1)
		if minX < -1.002 || maxX > 1.002 || minY < -1.002 || maxY > 1.002 {
			t.Fatalf("step %d left the window: x %v..%v y %v..%v", step, minX, maxX, minY, maxY)
		}
	}
	if flipsX < 2 || flipsY < 2 {
		t.Fatalf("expected several bounces on each axis, got x=%d y=%d", flipsX, flipsY)
	}
}

func TestArrowKeysStepSpeedAndSize(t *testing.T) {
	if got := adjustSpin(1, true); got <= 1 {
		t.Fatalf("up should tumble faster, got %v", got)
	}
	if got := adjustSpin(1, false); got >= 1 {
		t.Fatalf("down should tumble slower, got %v", got)
	}
	if got := adjustSpin(100, true); got != spinScaleMax {
		t.Fatalf("spin cap = %v, want %v", got, spinScaleMax)
	}
	if got := adjustSpin(0.001, false); got != spinScaleMin {
		t.Fatalf("spin floor = %v, want %v", got, spinScaleMin)
	}

	capScale := maxCubeScale(1280.0 / 720.0)
	if got := adjustSize(1, capScale, true); got <= 1 {
		t.Fatalf("right should grow the cube, got %v", got)
	}
	if got := adjustSize(1, capScale, false); got >= 1 {
		t.Fatalf("left should shrink the cube, got %v", got)
	}
	if got := adjustSize(10, capScale, true); got != capScale {
		t.Fatalf("size cap = %v, want %v", got, capScale)
	}
	if got := adjustSize(0.001, capScale, false); got != cubeScaleMin {
		t.Fatalf("size floor = %v, want %v", got, cubeScaleMin)
	}
}

func TestSizeEasesTowardTarget(t *testing.T) {
	current := float32(1)
	target := float32(1.12)
	next := approachScale(current, target, 1.0/60)
	if next <= current || next >= target {
		t.Fatalf("one frame should move only partway, got %v between %v and %v", next, current, target)
	}
	for i := 0; i < 180; i++ {
		current = approachScale(current, target, 1.0/60)
	}
	if math.Abs(float64(current-target)) > 1e-3 {
		t.Fatalf("size did not arrive: got %v, want %v", current, target)
	}

	current = 1
	shrunk := approachScale(current, 0.5, 0.05)
	if shrunk >= current || shrunk <= 0.5 {
		t.Fatalf("shrinking should move partway, got %v", shrunk)
	}
}

func TestMaxScaleFitsWhileTumbling(t *testing.T) {
	aspect := float32(1280) / 720
	scale := maxCubeScale(aspect)
	rotations := []mat4{
		(quat{w: 1}).mat(),
		axisAngle([3]float32{1, 1, 1}, 0.7).mat(),
		axisAngle([3]float32{1, 0, 0}, 0.9).mat(),
		axisAngle([3]float32{0, 1, 0}, 1.2).mat(),
		axisAngle([3]float32{0.2, 0.9, -0.4}, 2.4).mat(),
	}
	for i, rot := range rotations {
		minX, maxX, minY, maxY := ndcBox(rot, 0, 0, aspect, scale)
		if minX < -1.001 || maxX > 1.001 || minY < -1.001 || maxY > 1.001 {
			t.Errorf("rotation %d at max size sticks out: x %v..%v y %v..%v", i, minX, maxX, minY, maxY)
		}
	}
}
