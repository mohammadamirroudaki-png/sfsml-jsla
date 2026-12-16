function dA = dsteer(N, th)
n = (0:N-1).'; dA = 1j*pi*n*cos(th(:).') .* exp(1j*pi*n*sin(th(:).'));
end
