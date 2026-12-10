# Pi on a GPU

A CUDA program that computes decimal digits of pi on one NVIDIA GPU. After start-up the whole computation runs on the card: the Chudnovsky series by binary splitting, the division and square root, and the conversion from binary to decimal. Big-number multiplication goes through cuFFT.

On a rented machine with an A100 80GB and a 24-core AMD EPYC 7V13, it computes 1 billion digits in 6.2 seconds. y-cruncher 0.8.7 on the same machine's CPU takes 23.3 seconds.

## Timings

| Digits | y-cruncher, 24 cores | This program, A100 | Ratio |
|---|---|---|---|
| 100 million | 2.01 s | 0.76 s | 2.6x |
| 250 million | 5.19 s | 1.57 s | 3.3x |
| 500 million | 10.92 s | 3.00 s | 3.6x |
| 1 billion | 23.30 s | 6.2 s | 3.8x |

The y-cruncher column is its reported "Total Computation Time". The other column is wall time measured inside the program from the first line of `main`, so it includes 0.26 s to create the GPU context and 0.14 s to copy the digits into host memory. Neither column includes writing digits to disk. Timed from the shell, the whole process takes 6.4 s for 1 billion digits.

Where the time goes at 1 billion digits:

| Stage | This program | y-cruncher |
|---|---|---|
| Series | 4.63 s | 19.36 s |
| Division, inverse square root, final multiply | 0.51 s | 2.31 s |
| Conversion to decimal | 0.61 s | 1.63 s |
| GPU start-up | 0.26 s | |
| Copying digits to host memory | 0.14 s | |

## Correctness

Every digit was compared with y-cruncher's output file for eleven sizes between 1,000 and 1,000,000,000 digits, using `./pi N -check file`.

The building blocks have 41 tests that compare against GMP (`make test`). They cover multiplication, carry handling, the series tree, the reciprocal, the inverse square root and the decimal conversion.

FFT multiplication in double precision has no proof of exactness at these sizes. The program measures the rounding error of every coefficient of every product. The largest value in a 1-billion-digit run is 0.093, and a product whose error exceeds 0.25 is redone with smaller digits.

## Limits of the comparison

This is one GPU against the 24 cores that came with the rented machine. That CPU has no AVX-512, which y-cruncher uses when it is available, so a newer or larger CPU would narrow the gap.

y-cruncher computes many constants, checkpoints long runs, and works at sizes far beyond RAM by using disk. This program only computes pi and keeps everything in GPU memory. A 1-billion-digit run peaks at 40 GB, so an 80 GB card should reach about 2 billion digits. Nothing above 1 billion has been run.

The first run that used a new family of transform lengths was slower here, by about half a second in one case, and later runs were back to normal. The timings above are from later runs.

## How it works

### Multiplication (`bn.cuh`)

Numbers are arrays of 32-bit limbs in GPU memory. To multiply, each number is cut into signed digits of 16 to 22 bits, transformed, multiplied pointwise, transformed back, rounded and carried. Longer transforms get fewer bits per digit so the rounding error stays small.

A convolution of real length 2H runs as a complex transform of length H. Digit j and digit j+H are packed into one complex number and multiplied by exp(i pi j / 2H). That turns the product modulo x^H - i into a plain cyclic convolution, and the real and imaginary parts of the result are the low and high halves of the answer. On the A100, cuFFT's complex transforms moved 1.6 to 3 times as many data points per second as its real-to-complex ones at every length measured above a few thousand points, and one plan serves both directions. Switching from real transforms took the full run from 10.3 s to 7.5 s.

Transform lengths are a power of two times a power of one odd prime (3, 5 or 7). Lengths that mix two odd primes ran about 25% slower per point, and powers of two ran fastest, so a power of two is preferred when it is within 10% of the shortest allowed length.

Carries are resolved in parallel. Each limb first combines its own value with what spills over from the limb below. That is exact unless a borrow lands on a limb that is exactly zero, which random data almost never produces. When it happens, a second method computes for each block of 4096 limbs what carry comes out for each possible carry in, chains the blocks on the CPU, and finishes on the GPU.

Multiplications of the same size run as one batch, with one batched FFT plan and one kernel launch per step.

### Series (`series.cuh`)

The Chudnovsky series is summed by binary splitting on three integers P, Q and T per range of terms. Each leaf covers 16 to 34 consecutive terms and is computed by one GPU thread with 64-bit limbs. The tree is then merged level by level. All nodes of a level have nearly the same size, so a level is one batched multiplication: six forward transforms and three inverse ones per node give P = P1 P2, Q = Q1 Q2 and T = Q2 T1 + P1 T2, with the sum for T formed in the frequency domain.

Every node covers an even number of terms. The signs then line up so that the magnitudes follow the same merge rule with a plus sign, and the tree never has to subtract.

For 1 billion digits the series needs 70,513,672 terms. The tree has 2,097,152 leaves of 34 terms and 21 levels, and its root values are about 9 billion bits long.

### Division and square root (`newton.cuh`)

pi = 426880 sqrt(10005) Q / T. The reciprocal of T and the inverse square root of 10005 come from Newton iterations that start at 64 bits and roughly double the precision each step. Both iterations converge from below and every rounding is downward, so the running value is always a slight underestimate and the correction term is never negative. That keeps all the arithmetic unsigned.

### Conversion to decimal (`radix.cuh`)

The fractional part of pi is converted by divide and conquer. A node holds a fraction f that owes n digits. Its left child is f cut down to the precision that n/2 digits need, and its right child is the fractional part of f times 10^(n/2). All nodes of a level share the same power of 5 (the power of 2 is a shift), so a level is one batched multiplication by a shared operand that is transformed once. Nodes of 64 to 127 digits are finished by repeated multiplication by 10^9, one GPU thread per node.

## Building and running

You need the CUDA toolkit with cuFFT. The tests also need GMP. Everything here was built with CUDA 13.0 and g++ 11.4.

```
make pi
./pi 1000000000
./pi 1000000000 -check "Pi - Dec - Chudnovsky.txt"   # compare with a y-cruncher digit file
./pi 100000000 -out digits.txt                       # write the digits
./pi 1000000000 -profile                             # per-level timings and peak GPU memory
make test                                            # 41 tests against GMP
```

`dev` copies the folder to a remote GPU machine and runs a command there: `POD="ssh root@host" ./dev 'make test'`.

## Things that did not help

A gather step in which each thread owned 16 output limbs and also did the carry needed half as many coefficient evaluations and no intermediate buffer. It ran 45% slower, because each thread read its own run of memory and the reads were no longer coalesced across a warp.

Replacing the 64-bit division that turns a flat index into an item and a position with a floating-point multiply made no measurable difference.

FFT batches above 2^28 doubles per buffer were slower. At 2^29 the series took 7.0 s instead of 4.7 s.

## Not done

At the root of the tree only the top third of Q and T is needed. Truncating the inputs of the last merge would shorten that level's transforms by about a quarter.

Transform lengths are chosen by a fixed rule. Measured speeds differ between length families by up to 30%, so a table measured on the target GPU would pick better lengths at a few levels.

The Newton steps compute full products where wrapped (cyclic) products of about two thirds the length would do.
