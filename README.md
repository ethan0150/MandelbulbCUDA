# About
- `hw3_cpu.cpp`: A Mandelbulb renderer. CPU-based, sequential reference implementation.
- `hw3.cu`: GPU-based implementation, adapted from `hw3_cpu.cpp`.
# Environment
This project was tested on Taiwania 2, a HPC cluster provided by NCHC. Below are some of its relevant SW/HW specs:
- OS: Rocky Linux release 8.4
- GPU: Nvidia Tesla V100-SXM2-32GB
- CUDA version: 12.8
# How to run
Below is an example for rendering the testcase in `testcases/08.txt`, you may use values from any other .txt under `testcases`.
```bash
make
./hw3 -1.2 -0.51 -0.8 -0.271 -0.299 -0.379 4096 4096 08.png
```
The above testcase run for about 4.6 secs according to `ncu`.
