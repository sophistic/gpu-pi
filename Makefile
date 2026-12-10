NVCC = nvcc
FLAGS = -O3 -std=c++17 -diag-suppress 550

all: test_bn test_series test_newton test_radix pi

test_bn: test_bn.cu bn.cuh
	$(NVCC) $(FLAGS) test_bn.cu -lcufft -lgmp -o test_bn

test_series: test_series.cu series.cuh bn.cuh
	$(NVCC) $(FLAGS) test_series.cu -lcufft -lgmp -o test_series

test_newton: test_newton.cu newton.cuh series.cuh bn.cuh
	$(NVCC) $(FLAGS) test_newton.cu -lcufft -lgmp -o test_newton

test_radix: test_radix.cu radix.cuh newton.cuh series.cuh bn.cuh
	$(NVCC) $(FLAGS) test_radix.cu -lcufft -lgmp -o test_radix

pi: pi.cu radix.cuh newton.cuh series.cuh bn.cuh
	$(NVCC) $(FLAGS) pi.cu -lcufft -o pi

test: test_bn test_series test_newton test_radix
	./test_bn && ./test_series && ./test_newton && ./test_radix

clean:
	rm -f test_bn test_series test_newton test_radix pi
