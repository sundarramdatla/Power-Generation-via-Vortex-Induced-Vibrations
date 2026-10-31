# Hydropower Generation Using Vortex-Induced Vibrations

## Project Overview

Developed a Python-based computational fluid dynamics (CFD) model to investigate hydropower generation using vortex-induced vibrations (VIV). Periodic vortex shedding creates oscillating lift forces on a cylindrical bluff body, driving an attached magnet through an electromagnetic coil to generate electricity. The project explores the feasibility of harvesting renewable energy from low-velocity water flows.

## Theory

The model solves the two-dimensional incompressible Navier–Stokes equations to simulate fluid flow around an oscillating cylinder:

$$\frac{\partial \mathbf{u}}{\partial t}+(\mathbf{u}\cdot\nabla)\mathbf{u}=-\frac{1}{\rho}\nabla p+\nu\nabla^2\mathbf{u}+\mathbf{f}$$

$$\nabla\cdot\mathbf{u}=0$$

Vortex shedding frequency is characterized by the dimensionless Strouhal number:

$$St=\frac{f_sD}{U}$$

where \(f_s\) is the vortex shedding frequency, \(D\) is the cylinder diameter, and \(U\) is the inlet flow velocity.

## How It Was Built

Developed a Python CFD solver using a 161×161 Eulerian grid and a 100-point Lagrangian boundary mesh to model fluid–structure interactions. Implemented Chorin's projection method, finite-difference discretization, and Jacobi iteration for pressure correction, coupling the fluid and cylinder through a four-point Peskin immersed boundary kernel. Simulated 20,000 time steps using adaptive time stepping and a Courant–Friedrichs–Lewy (CFL) condition of 0.5 to maintain numerical stability.

Developed a statistical signal-processing methodology to identify vortex shedding frequencies by computing Pearson correlation coefficients between consecutive two-dimensional velocity fields, adjusted for changes in mean flow magnitude. Converted the resulting correlation time series from nonuniform adaptive time steps to a uniform 20 Hz sampling frequency using linear interpolation. Applied mean subtraction, linear detrending, Hann windowing, and Fast Fourier Transforms (FFT) to extract dominant oscillation frequencies from the correlation signal and calculate the Strouhal number.

## Results

Simulated a 0.2 m radius cylinder in 1.0 m/s inlet flow at Reynolds number 100, generating approximately **4.27 μW of electrical power** through electromagnetic induction. Frequency analysis produced a Strouhal number of **0.195**, compared with the experimental benchmark of 0.173, an absolute difference of 0.022. Results demonstrate the feasibility of VIV-based energy harvesting for low-power electronics and motivate further investigation into multi-cylinder configurations for increased power generation.

## Technologies

Python, NumPy, Matplotlib, Computational Fluid Dynamics, Numerical PDE Solvers, Finite Difference Methods, Chorin Projection, Immersed Boundary Method, Fluid–Structure Interaction, FFT, Time-Series Analysis.

## Research Paper

Detailed mathematical methodology, numerical implementation, validation, and experimental results are presented in my senior research paper:

[Energy Harvesting with Vortex-Induced Vibrations](https://archive.org/details/energy-harvesting-with-vortex-induced-vibrations-archive)
