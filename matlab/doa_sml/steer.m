function A = steer(N, th)
% ULA steering matrix, half-wavelength spacing, phase reference at element 1
A = exp(1j*pi*(0:N-1).'*sin(th(:).'));
end
