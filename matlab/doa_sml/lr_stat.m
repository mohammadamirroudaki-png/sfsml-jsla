function lr = lr_stat(md, eta, Rh, T)
% goodness-of-fit statistic of the structured model against the unstructured covariance
V = sml_V(md, eta); R = V*V' + eta(md.is2)*eye(md.N);
lr = 2*T*(sum(log(real(eig((R+R')/2)))) - sum(log(real(eig((Rh+Rh')/2)))) + real(trace(R\Rh)) - md.N);
end
