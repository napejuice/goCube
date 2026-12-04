#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in float inFace;

layout(location = 0) out vec3 fragColor;

layout(binding = 0) uniform Uniforms {
    mat4 mvp;
    vec4 colors[6];
} ubo;

void main() {
    gl_Position = ubo.mvp * vec4(inPosition, 1.0);
    fragColor = ubo.colors[int(inFace + 0.5)].rgb;
}
