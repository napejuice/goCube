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
		1 - 2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w), 0,
		2*(x*y-z*w), 1 - 2*(x*x+z*z), 2*(y*z+x*w), 0,
		2*(x*z+y*w), 2*(y*z-x*w), 1 - 2*(x*x+y*y), 0,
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
