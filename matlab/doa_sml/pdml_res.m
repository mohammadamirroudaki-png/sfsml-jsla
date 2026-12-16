function r = pdml_res(y, Yo, th, N)
r = norm(pperp([steer(N,th), Yo])*y)^2;
end
