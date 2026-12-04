package main

import "math"

// A corner of the cube. face is which side it belongs to, numbered 0 through 5.
// The color of that side is chosen separately and can change while the program runs.
type vertex struct {
	x, y, z float32
	face    float32
}

func cubeVertices() []vertex {
	face := func(id float32, corners [4][3]float32) []vertex {
		out := make([]vertex, 4)
		for i, p := range corners {
			out[i] = vertex{p[0], p[1], p[2], id}
		}
		return out
	}
	// Each face is listed counter-clockwise as seen from outside the cube.
	parts := [][]vertex{
		face(0, [4][3]float32{{-0.5, -0.5, 0.5}, {0.5, -0.5, 0.5}, {0.5, 0.5, 0.5}, {-0.5, 0.5, 0.5}}),
		face(1, [4][3]float32{{0.5, -0.5, -0.5}, {-0.5, -0.5, -0.5}, {-0.5, 0.5, -0.5}, {0.5, 0.5, -0.5}}),
		face(2, [4][3]float32{{-0.5, -0.5, -0.5}, {-0.5, -0.5, 0.5}, {-0.5, 0.5, 0.5}, {-0.5, 0.5, -0.5}}),
		face(3, [4][3]float32{{0.5, -0.5, 0.5}, {0.5, -0.5, -0.5}, {0.5, 0.5, -0.5}, {0.5, 0.5, 0.5}}),
		face(4, [4][3]float32{{-0.5, 0.5, 0.5}, {0.5, 0.5, 0.5}, {0.5, 0.5, -0.5}, {-0.5, 0.5, -0.5}}),
		face(5, [4][3]float32{{-0.5, -0.5, -0.5}, {0.5, -0.5, -0.5}, {0.5, -0.5, 0.5}, {-0.5, -0.5, 0.5}}),
	}
	var all []vertex
	for _, p := range parts {
		all = append(all, p...)
	}
	return all
}

func cubeIndices() []uint16 {
	var idx []uint16
	for face := uint16(0); face < 6; face++ {
		b := face * 4
		idx = append(idx, b, b+1, b+2, b+2, b+3, b)
	}
	return idx
}

// mat4 is a 4 by 4 matrix stored column by column, which is what Vulkan shaders expect.
type mat4 [16]float32

func mul(a, b mat4) mat4 {
	var o mat4
	for col := 0; col < 4; col++ {
		for row := 0; row < 4; row++ {
			o[col*4+row] = a[row]*b[col*4] + a[4+row]*b[col*4+1] + a[8+row]*b[col*4+2] + a[12+row]*b[col*4+3]
		}
	}
	return o
}

// frameUniforms is the block of numbers sent to the graphics card each frame.
// The colors sit after the matrix, which is how the shader expects them.
type frameUniforms struct {
	mvp    mat4
	colors [6][4]float32
}

// quat is a rotation. w is the amount of "no turn", and x, y, z are the turn itself.
type quat struct{ x, y, z, w float32 }

func qmul(a, b quat) quat {
	return quat{
		x: a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
		y: a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
		z: a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
		w: a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
	}
}

func qnorm(q quat) quat {
	l := float32(math.Sqrt(float64(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)))
	return quat{q.x / l, q.y / l, q.z / l, q.w / l}
}

func axisAngle(axis [3]float32, angle float32) quat {
	half := float64(angle) * 0.5
	s := float32(math.Sin(half))
	axis = norm(axis)
	return quat{axis[0] * s, axis[1] * s, axis[2] * s, float32(math.Cos(half))}
}

func (q quat) mat() mat4 {
	x, y, z, w := q.x, q.y, q.z, q.w
	return mat4{
		1 - 2*(y*y+z*z), 2 * (x*y + z*w), 2 * (x*z - y*w), 0,
		2 * (x*y - z*w), 1 - 2*(x*x+z*z), 2 * (y*z + x*w), 0,
		2 * (x*z + y*w), 2 * (y*z - x*w), 1 - 2*(x*x+y*y), 0,
		0, 0, 0, 1,
	}
}

func perspective(fovy, aspect, near, far float32) mat4 {
	f := float32(1 / math.Tan(float64(fovy)/2))
	m := mat4{}
	m[0] = f / aspect
	m[5] = -f // Vulkan's window Y axis points down.
	m[10] = far / (near - far)
	m[11] = -1
	m[14] = (near * far) / (near - far)
	return m
}

func lookAt(eye, center, up [3]float32) mat4 {
	f := norm(sub(center, eye))
	s := norm(cross(f, up))
	u := cross(s, f)
	return mat4{
		s[0], u[0], -f[0], 0,
		s[1], u[1], -f[1], 0,
		s[2], u[2], -f[2], 0,
		-dot(s, eye), -dot(u, eye), dot(f, eye), 1,
	}
}

func sub(a, b [3]float32) [3]float32 { return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }

func dot(a, b [3]float32) float32 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

func cross(a, b [3]float32) [3]float32 {
	return [3]float32{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func norm(v [3]float32) [3]float32 {
	l := float32(math.Sqrt(float64(dot(v, v))))
	return [3]float32{v[0] / l, v[1] / l, v[2] / l}
}

// The camera sits on this point and looks at the origin. The cube slides
// on the glass in front of that camera, so it stays the same size as it moves.
func cameraEye() [3]float32 { return [3]float32{1.8, 1.4, 2.6} }

const (
	cubeFovy = math.Pi / 4
	cubeNear = 0.1
	cubeFar  = 50

	// spinScale multiplies the tumble. 1 is the speed the cube starts at.
	spinScaleMin  = 0.2
	spinScaleMax  = 4
	spinScaleStep = 1.25

	// cubeScale 1 is the size the cube starts at.
	cubeScaleMin  = 0.3
	cubeScaleStep = 1.12
)

// cameraAxes matches lookAt: right and up lie on the window, forward points
// from the camera toward the origin.
func cameraAxes() (right, up, forward [3]float32) {
	forward = norm(sub([3]float32{}, cameraEye()))
	right = norm(cross(forward, [3]float32{0, 1, 0}))
	up = cross(right, forward)
	return
}

func cameraDistance() float32 {
	eye := cameraEye()
	return float32(math.Sqrt(float64(dot(eye, eye))))
}

func translation(v [3]float32) mat4 {
	return mat4{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		v[0], v[1], v[2], 1,
	}
}

func scaling(s float32) mat4 {
	return mat4{
		s, 0, 0, 0,
		0, s, 0, 0,
		0, 0, s, 0,
		0, 0, 0, 1,
	}
}

// adjustSpin steps the tumble faster or slower, and stops at a slowest and fastest.
func adjustSpin(scale float32, faster bool) float32 {
	if faster {
		scale *= spinScaleStep
		if scale > spinScaleMax {
			return spinScaleMax
		}
		return scale
	}
	scale /= spinScaleStep
	if scale < spinScaleMin {
		return spinScaleMin
	}
	return scale
}

// adjustSize steps the cube bigger or smaller. cap is the largest size that
// still fits in the window while the cube tumbles.
func adjustSize(scale, cap float32, bigger bool) float32 {
	if bigger {
		scale *= cubeScaleStep
		if scale > cap {
			return cap
		}
		return scale
	}
	scale /= cubeScaleStep
	if scale < cubeScaleMin {
		return cubeScaleMin
	}
	return scale
}

// approachScale moves the drawn size toward the size the keys asked for.
// One frame only covers part of the gap, so the cube eases instead of popping.
func approachScale(current, target, dt float32) float32 {
	if current <= 0 {
		return target
	}
	if float32(math.Abs(float64(current-target))) < 0.0001 {
		return target
	}
	// tau is the catch-up time. A smaller number finishes the change sooner.
	const tau = 0.12
	blend := 1 - math.Exp(float64(-dt/tau))
	if blend > 1 {
		blend = 1
	}
	ratio := float64(target / current)
	return current * float32(math.Pow(ratio, blend))
}

func mulPoint(m mat4, v [3]float32) [3]float32 {
	return [3]float32{
		m[0]*v[0] + m[4]*v[1] + m[8]*v[2] + m[12],
		m[1]*v[0] + m[5]*v[1] + m[9]*v[2] + m[13],
		m[2]*v[0] + m[6]*v[1] + m[10]*v[2] + m[14],
	}
}

func cubeCorners() [8][3]float32 {
	s := float32(0.5)
	var corners [8][3]float32
	i := 0
	for _, x := range []float32{-s, s} {
		for _, y := range []float32{-s, s} {
			for _, z := range []float32{-s, s} {
				corners[i] = [3]float32{x, y, z}
				i++
			}
		}
	}
	return corners
}

// maxCubeScale is the largest size that still fits while the cube tumbles,
// with a little room left so it can keep bouncing.
func maxCubeScale(aspect float32) float32 {
	const margin = 0.92
	focal := float32(1 / math.Tan(float64(cubeFovy)/2))
	tighter := aspect
	if tighter > 1 {
		tighter = 1
	}
	k := margin * tighter / focal
	halfDiag := float32(math.Sqrt(0.75))
	rMax := k * cameraDistance() / float32(math.Sqrt(float64(1+k*k)))
	return rMax / halfDiag
}

// screenLimits is how far the cube's center may travel along the window
// (x to the right, y up) before a corner touches the edge. The spin and the
// size both change the cube's outline, so the limits change with them.
func screenLimits(rot mat4, scale, aspect, eyeDist, fovy float32) (xMin, xMax, yMin, yMax float32) {
	right, up, forward := cameraAxes()
	focal := float32(1 / math.Tan(float64(fovy)/2))
	xMin, yMin = float32(math.Inf(-1)), float32(math.Inf(-1))
	xMax, yMax = float32(math.Inf(1)), float32(math.Inf(1))
	for _, corner := range cubeCorners() {
		world := mulPoint(rot, corner)
		world[0] *= scale
		world[1] *= scale
		world[2] *= scale
		rx := dot(right, world)
		ry := dot(up, world)
		// denom is the corner's depth. Larger means it projects smaller.
		denom := eyeDist - (-dot(forward, world))
		if denom < 0.001 {
			continue
		}
		limX := aspect / focal * denom
		limY := denom / focal
		if low := -limX - rx; low > xMin {
			xMin = low
		}
		if high := limX - rx; high < xMax {
			xMax = high
		}
		if low := -limY - ry; low > yMin {
			yMin = low
		}
		if high := limY - ry; high < yMax {
			yMax = high
		}
	}
	return
}
