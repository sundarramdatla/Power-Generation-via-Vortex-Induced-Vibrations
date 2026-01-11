# Hydropower with Vortex Induced Vibrations

Vortex induced vibrations (VIV) are well studied oscillations created by the phonemon of vortex shedding, where flow is periodically seperated from the surface of a bluff body leading to periodic lift forces.
Potential application to generate low power and clean hydropower energy is explored here using vortex induced vibrations of a cylinder driving an electromagnet through a coil of wire to generate current in low-knot flow.
Due to high computational times, a cylinder of radius 0.2m and 1.0 kg in 1.0 m/s inlet flow at Reynolds number 100 is initialized to drive a magnet with 0.2 Am^2 magnetic moment in a 10 Ohm resistor load, which delivers approximately 4 microwatts of power.

Results suggest that a VIV-driven hydropower system can be used to power low power electronic systems and lend a unique advantage over other hydropower systems due to the ease of scaling up such a system to have dozens of cylidners to couple and deliver commercial level of power.


A 161x161 Eulerian mesh is initialized in a 5x5 meter domain. A seperate 100 point Langrangian mesh is initialized to define the cylinder's boundary. 
The 2-D incompressible Navier-Stokes equation is solved via Chorin's projection method and Jacobi's iterative method is used to solve for pressure corrections. 
A 4-point Peskin kernel method is used to treat fluid-structure interaction and capture the VIV effects by coupling the Eulerian and Langrangian mesh at every time step.
Simulation uses 20000 time steps with adaptive time stepping and Courant-Friedrichs-Lewy condition of 0.5 to improve numerical stability. 

To verify accuracy of wake behavior, a statistical method is used to calculate correlational coefficients of the flow at each time step and using Fast-Fourier-Transform (FFT) to 
ascertain the vortex shedding frequency to calculate a Strouhal number of 0.195, which matches experimental data on cylindrical flow Strouhal number of 0.173 with an error of +0.0221. 

Rigorous details on methodology, parameters, and results are summarized in my senior research: https://archive.org/details/energy-harvesting-with-vortex-induced-vibrations-archive

