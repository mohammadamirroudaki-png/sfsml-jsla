from core05 import *
K, Mk, Mc, Mf, T = 2, 4, 2, 2, 1000
def table(N, wins):
    R, S = cost_shared(N, K, T)
    print("N=%d  (shared per data set: R(0) %.3g, SOBI %.3g CMA)" % (N, R, S))
    for G in [25, 200]:
        J = cost_joint(G, N, K, Mk)
        rows = [("joint PDML (all %d angles)" % Mk, J), ("direct injection", cost_direct(G, N, K, Mc, Mf)), ("direct + derivative cols", cost_direct(G, N, K, Mc, Mf, True))]
        rows += [("SINR window Ns=%d l=%d NB=%d%s" % (ns, l, (N-ns)//l+1, " (non-overlap)" if l == ns else ""), cost_window(G, N, K, Mc, ns, l)) for ns, l in wins]
        print("  G=%d" % G)
        for nm, c in rows:
            print("    %-36s per group %9.3g | speed-up/group %8.1f | total %8.1f | w/o R(0) %8.1f" % (nm, c, J/c, (R+S+K*J)/(R+S+K*c), (S+K*J)/(S+K*c)))
    print("  optional joint GN step: %.0f CMA per group" % (N*(Mk+K)**2 + c_(Mk)))
table(16, [(8, 1), (6, 2), (8, 2), (7, 3), (4, 4)])
table(32, [(11, 3), (12, 4), (14, 2), (8, 8), (4, 4)])
