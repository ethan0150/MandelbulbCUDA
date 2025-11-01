#include <cuda_runtime.h>
#include <cuda.h>
#ifdef __CUDA_ARCH__
#define GLM_FORCE_CUDA
#endif
#define GLM_FORCE_SWIZZLE
#include <glm/glm.hpp>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <lodepng.h>

//#define GLM_FORCE_SWIZZLE  // vec3.xyz(), vec3.xyx() ...ect, these are called "Swizzle".
// https://glm.g-truc.net/0.9.1/api/a00002.html

// for the usage of glm functions
// please refer to the document: http://glm.g-truc.net/0.9.9/api/a00143.html
// or you can search on google with typing "glsl xxx"
// xxx is function name (eg. glsl clamp, glsl smoothstep)

#define pi 3.1415926535897932384626433832795f

typedef glm::vec2 vec2;  // doube precision 2D vector (x, y) or (u, v)
typedef glm::vec3 vec3;  // 3D vector (x, y, z) or (r, g, b)
typedef glm::vec4 vec4;  // 4D vector (x, y, z, w)
typedef glm::mat3 mat3;  // 3x3 matrix

unsigned int num_threads;  // number of thread
unsigned int width;        // image width
unsigned int height;       // image height
vec2 iResolution;          // just for convenience of calculation

#define AA 3  // anti-aliasing

#define power 8.0f           // the power of the mandelbulb equation
#define md_iter 24          // the iteration count of the mandelbulb
#define ray_step 10000      // maximum step of ray marching
#define shadow_step 1500    // maximum step of shadow casting
#define step_limiter 0.2f    // the limit of each step length
#define ray_multiplier 0.1f  // prevent over-shooting, lower value for higher quality
#define bailout 2.0f         // escape radius
#define eps 0.0005f          // precision
#define FOV 1.5f             // fov ~66deg
#define far_plane 100.f      // scene depth

#define gloss 32.f // specular gloss

vec3 camera_pos;  // camera position in 3D space (x, y, z)
vec3 target_pos;  // target position in 3D space (x, y, z)

__constant__ vec3 ro, ta, sd, cf, cs, cu;
__constant__ vec3 sc = vec3(1., .9, .717);
__constant__ vec3 ambc = vec3(0.3);
__constant__ vec2 e = vec2(eps, 0.);

unsigned char* raw_image;  // 1D image
//unsigned char** image;     // 2D image

// save raw_image to PNG file
void write_png(const char* filename) {
    unsigned error = lodepng_encode32_file(filename, raw_image, width, height);

    if (error) printf("png error %u: %s\n", error, lodepng_error_text(error));
}

// mandelbulb distance function (DE)
// v = v^8 + c
// p: current position
// trap: for orbit trap coloring : https://en.wikipedia.org/wiki/Orbit_trap
// return: minimum distance to the mandelbulb surface
__device__ __forceinline__ float md(vec3& p, float& trap) {
    vec3 v = p;
    float dr = 1.;             // |v'|
    //float r = glm::length(v);  // r = |v| = sqrt(x^2 + y^2 + z^2)
    float r = glm::length(v);  // r = |v| = sqrt(x^2 + y^2 + z^2)
    trap = r;

    //for (int i = 0; i < md_iter; ++i) {
    //#pragma unroll
    for (int i = 0; !(i >= md_iter || (i > 0 && r > bailout)); ++i) {
        float theta = atan2f(v.y, v.x) * power;
        float phi = asinf(v.z / r) * power;
        float s_phi, s_theta, c_phi, c_theta;
        sincosf(theta, &s_theta, &c_theta);
        sincosf(phi, &s_phi, &c_phi);
        float r2 = r * r;
        float r4 = r2 * r2;
        dr = power * r * r2 * r4 * dr + 1.;
        v = p + r4 * r4 *
                vec3(c_theta * c_phi, c_phi * s_theta, -s_phi);  // update vk+1

        // orbit trap for coloring
        trap = glm::min(trap, r);

        r = glm::length(v);      // update r
        //if (r > bailout) break;  // if escaped
    }
    return 0.5 * logf(r) * r / dr;  // mandelbulb's DE function
}

// clamp function that make use of the __saturatef intrinsic
__device__ __forceinline__ vec3 vec3clamp01(vec3 v){
    return vec3(__saturatef(v.x), __saturatef(v.y), __saturatef(v.z));
}

__device__ __forceinline__ vec3 vec3Norm(vec3 v){
    return v * rnorm3df(v.x, v.y, v.z);
}

// scene mapping
__device__ __forceinline__ float map(vec3 p, float& trap, int& ID) {
    //float rt_x, rt_y;
    //sincosf((pi/2.f), &rt_y, &rt_x);
    //vec3 rp = mat3(1., 0., 0., 0., rt_x, -rt_y, 0., rt_y, rt_x) *
    //          p;  // rotation matrix, rotate 90 deg (pi/2) along the X-axis
    vec3 rp = vec3(p.x, -p.z, p.y);
    ID = 1;
    return md(rp, trap);
}

// dummy function
// becase we dont need to know the ordit trap or the object ID when we are calculating the surface
// normal
__device__ __forceinline__ float map(vec3 p) {
    float dmy;  // dummy
    int dmy2;    // dummy2
    return map(p, dmy, dmy2);
}

// simple palette function (borrowed from Inigo Quilez)
// see: https://www.shadertoy.com/view/ll2GD3
__device__ __forceinline__ vec3 pal(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return a + b * glm::cos(2.f * pi * (c * t + d));
}

// second march: cast shadow
// also borrowed from Inigo Quilez
// see: http://www.iquilezles.org/www/articles/rmshadows/rmshadows.htm
__device__ __forceinline__ float softshadow(vec3& ro, vec3& rd, float k) {
    float res = 1.0;
    float t = 0.;  // total distance
    //#pragma unroll 10
    for (int i = 0; i < shadow_step; ++i) {
        float h = map(ro + rd * t);
        res = glm::min(
            res, k * h / t);  // closer to the objects, k*h/t terms will produce darker shadow
        if (res < 0.02) return 0.02;
        t += glm::clamp(h, .001f, step_limiter);  // move ray
    }
    return glm::clamp(res, .02f, 1.f);
}

// use gradient to calc surface normal
__device__ __forceinline__ vec3 calcNor(vec3& p) {
    //vec2 e = vec2(eps, 0.);
    return vec3Norm(vec3(map(p + e.xyy()) - map(p - e.xyy()),  // dx
        map(p + e.yxy()) - map(p - e.yxy()),                    // dy
        map(p + e.yyx()) - map(p - e.yyx())                     // dz
        ));
}

// first march: find object's surface
__device__ __forceinline__ float trace(vec3& ro, vec3& rd, float& trap, int& ID) {
    float t = 0;    // total distance
    float len = 0;  // current distance
    //#pragma unroll 10
    for (int i = 0; i < ray_step; ++i) {
        len = map(ro + rd * t, trap,
            ID);  // get minimum distance from current ray position to the object's surface
        if (glm::abs(len) < eps || t > far_plane) break;
        t += len * ray_multiplier;
    }
    return t < far_plane
               ? t
               : -1.;  // if exceeds the far plane then return -1 which means the ray missed a shot
}

__global__ void myKernel __launch_bounds__(256, 8) (
//__global__ void myKernel (
    vec3 camera_pos,
    vec3 target_pos,
    int width,
    int height,
    vec2 res,
    cudaPitchedPtr img)
{
    float fcol_r = 0.0;
    float fcol_g = 0.0;
    float fcol_b = 0.0;

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= height || j >= width) return;

    unsigned char *pix = (unsigned char *)img.ptr + i * img.pitch + j * 4;

    //#pragma unroll
    for(int m = 0; m < AA; m++){
        //#pragma unroll
        for (int n = 0; n < AA; n++){
            vec2 p = vec2(j, i) + vec2(m, n) / (float)AA;

            //---convert screen space coordinate to (-ap~ap, -1~1)
            // ap = aspect ratio = width/height
            vec2 uv = (-res.xy() + 2.f * p) / res.y;
            uv.y *= -1;  // flip upside down
            //---

            //---create camera
            vec3 rd = vec3Norm(uv.x * cs + uv.y * cu + FOV * cf);  // ray direction
            //---

            //---marching
            float trap;  // orbit trap
            int objID;    // the object id intersected with
            float d = trace(ro, rd, trap, objID);
            //---

            //---lighting
            vec3 col(0.);                          // color
            //---

            //---coloring
            if (d < 0.) {        // miss (hit sky)
                col = vec3(0.);  // sky color (black)
            } else {
                vec3 pos = ro + rd * d;              // hit position
                vec3 nr = calcNor(pos);              // get surface normal
                vec3 hal = vec3Norm(sd - rd);  // blinn-phong lighting model (vector
                                                        // h)
                // for more info:
                // https://en.wikipedia.org/wiki/Blinn%E2%80%93Phong_shading_model

                // use orbit trap to get the color
                col = pal(trap - .4, vec3(.5), vec3(.5), vec3(1.),
                    vec3(.0, .1, .2));  // diffuse color

                // simple blinn phong lighting model
                float amb =
                    (0.7 + 0.3 * nr.y) *
                    (0.2 + 0.8 * __saturatef(0.05 * logf(trap)));  // self occlution
                
                vec3 tmp_ro = pos + .001f * nr;
                //float sdw = softshadow(tmp_ro, sd, 16.f);         // shadow
                //float dif = glm::clamp(glm::dot(sd, nr), 0.f, 1.f) * softshadow(tmp_ro, sd, 16.f);   // diffuse
                float dif = __saturatef(glm::dot(sd, nr)) * softshadow(tmp_ro, sd, 16.f);   // diffuse
                float spe = glm::pow(__saturatef(glm::dot(nr, hal)), gloss) *
                                dif;  // self shadow

                vec3 lin(0.);
                lin += ambc * (.05f + .95f * amb);  // ambient color * ambient
                lin += sc * dif * 0.8f;            // diffuse * light color * light intensity
                col *= lin;

                col = glm::pow(col, vec3(.7, .9, 1.));  // fake SSS (subsurface scattering)
                col += spe * 0.8;                       // specular
            }
            //---

            //col = glm::clamp(glm::pow(col, vec3(.4545)), 0.f, 1.f);  // gamma correction
            col = vec3clamp01(glm::pow(col, vec3(.4545)));  // gamma correction
            // fcol += vec4(col, 1.);
            fcol_r += col.r;
            fcol_g += col.g;
            fcol_b += col.b;
        }
    }
    // fcol /= (float)(AA * AA);
    fcol_r /= (float)(AA * AA);
    fcol_g /= (float)(AA * AA);
    fcol_b /= (float)(AA * AA);
    // convert float (0~1) to unsigned char (0~255)
    // fcol *= 255.0;
    fcol_r *= 255.0;
    fcol_g *= 255.0;
    fcol_b *= 255.0;

    pix[0] = (unsigned char)fcol_r;  // r
    pix[1] = (unsigned char)fcol_g;  // g
    pix[2] = (unsigned char)fcol_b;  // b
    pix[3] = 255;                    // a
    
    return;
}

int main(int argc, char** argv) {
    // ./hw3 [x1] [y1] [z1] [x2] [y2] [z2] [width] [height] [filename]
    // x1 y1 z1: camera position in 3D space
    // x2 y2 z2: target position in 3D space
    // width height: image size
    // filename: filename
    assert(argc == 10);

    //---init arguments
    camera_pos = vec3(atof(argv[1]), atof(argv[2]), atof(argv[3]));
    target_pos = vec3(atof(argv[4]), atof(argv[5]), atof(argv[6]));
    width = atoi(argv[7]);
    height = atoi(argv[8]);

    vec3 h_sd = glm::normalize(camera_pos);
    vec3 h_cf = glm::normalize(target_pos - camera_pos);
    vec3 h_cs = glm::normalize(glm::cross(h_cf, vec3(0., 1., 0.)));
    vec3 h_cu = glm::normalize(glm::cross(h_cs, h_cf));

    cudaMemcpyToSymbol(ro, &camera_pos, sizeof(vec3));
    cudaMemcpyToSymbol(ta, &target_pos, sizeof(vec3));
    cudaMemcpyToSymbol(sd, &h_sd, sizeof(vec3));
    cudaMemcpyToSymbol(cf, &h_cf, sizeof(vec3));
    cudaMemcpyToSymbol(cs, &h_cs, sizeof(vec3));
    cudaMemcpyToSymbol(cu, &h_cu, sizeof(vec3));
    
    dim3 blockShape(16, 16);
    dim3 gridShape(
        (width + blockShape.x - 1)/blockShape.x,
        (height + blockShape.y - 1)/blockShape.y
    );

    float total_pixel = width * height;
    iResolution = vec2(width, height);

    raw_image = new unsigned char[width * height * 4];

    cudaPitchedPtr img;
    cudaError_t err;

    if (err = cudaMallocPitch(&img.ptr, &img.pitch, width * 4 * sizeof(unsigned char), height)){
        printf("error @ line %d: %s", __LINE__ - 1, cudaGetErrorString(err));
        delete[] raw_image;
        exit(1);
    }

    myKernel<<<gridShape, blockShape>>>(
        camera_pos,
        target_pos,
        width,
        height,
        iResolution,
        img
    );

    if (err = cudaDeviceSynchronize()){
        printf("error @ line %d: %s", __LINE__ - 1, cudaGetErrorString(err));
        delete[] raw_image;
        exit(1);
    }
    
    if (err = cudaMemcpy2D(
        raw_image,
        width * 4 * sizeof(unsigned char),
        img.ptr,
        img.pitch,
        width * 4 * sizeof(unsigned char),
        height,
        cudaMemcpyDeviceToHost
    )){
        printf("error @ line %d: %s", __LINE__ - 1, cudaGetErrorString(err));
        delete[] raw_image;
        exit(1);
    }

    if(err = cudaFree(img.ptr)){
        printf("error @ line %d: %s", __LINE__ - 1, cudaGetErrorString(err));
        delete[] raw_image;
        exit(1);
    }

    write_png(argv[9]);
    delete[] raw_image;
    return 0;
}
