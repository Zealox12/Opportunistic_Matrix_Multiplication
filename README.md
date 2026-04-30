# Opportunistic_Matrix_Multiplication

## Step 1: Baseline Algorithms
mkdir -Force results/step_1; python opp.py --mode step_1 | tee results/step_1/step_1_results.txt

## Step 1 (GF2): Exact Optimizations
mkdir -Force results/step_1_gf2; python opp.py --mode step_1_gf2 | tee results/step_1_gf2/step_1_gf2_results.txt

## Step 2: Dependent Rounding
mkdir -Force results/step_2; python opp.py --mode step_2 | tee results/step_2/step_2_results.txt

## Step 3: SNAP Graph
mkdir -Force results/step_3_snap; python opp.py --mode step_3_snap | tee results/step_3_snap/step_3_snap_results.txt

## Step 4: High-Order Matrices (Forces the larger matrix sizes)
mkdir -Force results/step_4_high_order; python opp.py --mode step_4_high --sizes 32,64,128,264 | tee results/step_4_high_order/step_4_high_results.txt

## Step 4: CUDA Scaling (If you have an NVIDIA GPU set up)
mkdir -Force results/step_4_cuda; python opp.py --mode step_4_cuda --sizes 64,128,256,512 | tee results/step_4_cuda/step_4_cuda_results.txt
