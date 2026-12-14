## Divergence-conforming DG FEniCS/Dolfin code for Oseen equation with control
from dolfin import *
import numpy as np;     from mshr import *;     from scipy import sparse
from scipy.sparse import identity,  csr_matrix,  spmatrix,    lil_matrix
import scipy.sparse as sp;      import os;      import sys;     import sympy as sym
import time;        start_time = time.time()

nu = Expression('1 + 0.01*x[0]*x[0]',degree=2);    sigma = 1;      lam = 1;      kappa = 1 #parameters
beta = Expression(('x[0]','-x[1]'),degree=1);   div_beta = Expression('0',degree=1)

# Use SymPy to compute right hand sides from the manufactured solutions
from sympy import exp,cos,sin, pi, Min,Max
x, y = sym.symbols('x[0],x[1]')
nux = 1 + 0.01*x*x;    b1 = x;    b2 = -y;    pow = 50;
pex1 = cos(2*pi*x)*cos(2*pi*y);    qex1 = cos(2*pi*x)*cos(2*pi*y)
yex = x*x*y*y*(1-x)*(1-x)*(1-y)*(1-y)
wex = sin(2*pi*x)*sin(2*pi*x)*sin(2*pi*y)*sin(2*pi*y)
yex1 = sym.diff(yex,y);     yex2 = -sym.diff(yex,x);     wex1 = sym.diff(wex,y);     wex2 = -sym.diff(wex,x)
u_ex1 = Min(0.5,Max(-0.5,-wex1));        u_ex2 = Min(0.5,Max(-0.5,-wex2))
f1= -nux*(sym.diff(sym.diff(yex1,x),x)+sym.diff(sym.diff(yex1,y),y))-(sym.diff(nux,x)*sym.diff(yex1,x)+sym.diff(nux,y)*sym.diff(yex1,y))+b1*(sym.diff(yex1, x))+b2*(sym.diff(yex1,y))+sigma*yex1+(sym.diff(pex1,x))-u_ex1
f2= -nux*(sym.diff(sym.diff(yex2,x),x)+sym.diff(sym.diff(yex2,y),y))-(sym.diff(nux,x)*sym.diff(yex2,x)+sym.diff(nux,y)*sym.diff(yex2,y))+b1*(sym.diff(yex2,x))+b2*(sym.diff(yex2,y))+sigma*yex2+(sym.diff(pex1,y))-u_ex2
yd1= nux*(sym.diff(sym.diff(wex1,x),x)+sym.diff(sym.diff(wex1,y),y))+(sym.diff(nux,x)*sym.diff(wex1,x)+sym.diff(nux,y)*sym.diff(wex1,y))+b1*(sym.diff(wex1,x))+b2*(sym.diff(wex1,y))-sigma*wex1+(sym.diff(qex1,x))+yex1
yd2= nux*(sym.diff(sym.diff(wex2,x),x)+sym.diff(sym.diff(wex2,y),y))+(sym.diff(nux,x)*sym.diff(wex2,x)+sym.diff(nux,y)*sym.diff(wex2,y))+b1*(sym.diff(wex2,x))+b2*(sym.diff(wex2,y))-sigma*wex2+(sym.diff(qex1,y))+yex2
y1= sym.simplify(yex1);    y2= sym.simplify(yex2);    w1= sym.simplify(wex1);    w2= sym.simplify(wex2)
f1= sym.simplify(f1);      f2= sym.simplify(f2);      yd1= sym.simplify(yd1);    yd2= sym.simplify(yd2)
u_ex1= sym.simplify(u_ex1); u_ex2= sym.simplify(u_ex2); ue_1= sym.printing.ccode(u_ex1); ue_2= sym.printing.ccode(u_ex2)
y_1=sym.printing.ccode(y1); y_2=sym.printing.ccode(y2); w_1=sym.printing.ccode(w1); w_2=sym.printing.ccode(w2)
f_1=sym.printing.ccode(f1); f_2=sym.printing.ccode(f2); yd_1=sym.printing.ccode(yd1); yd_2=sym.printing.ccode(yd2)

pex= Expression('cos(2*pi*x[0])*cos(2*pi*x[1])',degree = 8);
qex = Expression('cos(2*pi*x[0])*cos(2*pi*x[1])',degree = 8)
yex= Expression((y_1,y_2),degree=8); wex= Expression((w_1,w_2),degree=8); uex= Expression((ue_1,ue_2),degree=8)
f = Expression((f_1,f_2),degree=8);     yd = Expression((yd_1,yd_2),degree=8)

DIM_A = []; L2P = []; L2Q = []; L2U = []; L2Y = []; H1Y = []; L2W = []; H1W = []; ETA = []; TE = []

M = 2 # initial mesh
mesh = UnitSquareMesh(M,M,'crossed')

max_itr = 6;       TOL = 1e-4
for i in range(max_itr):
    mesh = refine(mesh)
    cell = triangle
    V = FiniteElement("BDM", cell, 1);  P = FiniteElement('DG', cell, 0);   R = FiniteElement('Real', cell, 0)
    U = VectorElement('DG', cell, 0); Mixed_element1 = MixedElement([V,P,R,V,P,R,U]); W = FunctionSpace(mesh, Mixed_element1)
    Tdof = 2*W.sub(0).dim()+2*W.sub(1).dim()+W.sub(6).dim();        DIM_A.append(Tdof)
    def boundary(x, on_boundary):
        return on_boundary
    bc = [DirichletBC(W.sub(0),(0,0),boundary), DirichletBC(W.sub(3),(0,0),boundary)]
    
    # control bounds and initial guesses
    N= 10;       nt = mesh.num_cells();      u0 =   [0.1]*2*nt;     mu0 =  [0.3]*2*nt
    Ana = np.zeros([2*nt,N]);       Anb = np.zeros([2*nt,N])
    AnA1 = set();       AnA2 = set();       AnB1 = set();       AnB2 = set()
    
    for n in range(N):
        for i in range(nt):
          if u0[2*i] + mu0[2*i] > 0.5 :
             Anb[2*i][n+1] = 1;         BB = {i};       AnB1 = AnB1.union(BB)
          if u0[2*i] + mu0[2*i] < -0.5 :
             Ana[2*i][n+1] = 1;         AA = {i};       AnA1 = AnA1.union(AA)
          if u0[2*i+1] + mu0[2*i+1] > 0.5 :
             Anb[2*i+1][n+1] = 1;       BB = {i};       AnB2 = AnB2.union(BB)
          if u0[2*i+1] + mu0[2*i+1] < -0.5 :
             Ana[2*i+1][n+1] = 1;       AA = {i};       AnA2 = AnA2.union(AA)
    
        if n >=1 and all(x == y for x, y in zip(Ana[:,n+1], Ana[:,n])) and all(x == y for x, y in zip(Anb[:,n+1], Anb[:,n])):
            break
        else:
        
            cell_markersA1 = MeshFunction('size_t', mesh, mesh.topology().dim()); cell_markersA2 = MeshFunction('size_t', mesh, mesh.topology().dim())
            cell_markersB1 = MeshFunction('size_t', mesh, mesh.topology().dim()); cell_markersB2 = MeshFunction('size_t', mesh, mesh.topology().dim())
            cell_markersA1.set_all(0);  cell_markersA2.set_all(0);  cell_markersB1.set_all(0);  cell_markersB2.set_all(0)
            for index in AnA1:
                cell_markersA1.array()[index] = 1  # Mark the triangles in the active-set AnA1 as 1
            for index in AnB1:
                cell_markersB1.array()[index] = 1  # Mark the triangles in the active-set AnB1 as 1
                
            for index in AnA2:
                cell_markersA2.array()[index] = 1  # Mark the triangles in the active-set AnA2 as 1
            for index in AnB2:
                cell_markersB2.array()[index] = 1  # Mark the triangles in the active-set AnB2 as 1

            V1 = FunctionSpace(mesh,'DG',0)
            # Create charateristic function for each
            chi_A1 = Function(V1);  chi_A2 = Function(V1);  chi_B1 = Function(V1);  chi_B2 = Function(V1)
            chi_A1.vector()[:] = cell_markersA1.array();        chi_A2.vector()[:] = cell_markersA2.array()
            chi_B1.vector()[:] = cell_markersB1.array();        chi_B2.vector()[:] = cell_markersB2.array()
            
            # parameters
            h = CellDiameter(mesh);         ip = 6;         gamma = ip*nu;      n = FacetNormal(mesh)
            
            # Test / trial functions
            (y,p,c1,w,q,c2,u) = TrialFunctions(W);      (v1,phi1,d1,v2,phi2,d2,v3) = TestFunctions(W)
            
            # DG scheme formulation for state
            a1 = inner(nu*grad(y),grad(v1))*dx - p*div(v1)*dx + phi1*div(y)*dx + p*d1*dx - c1*phi1*dx + (sigma-div_beta)*inner(y,v1)*dx - dot(u,v1)*dx - inner(y,grad(v1)*beta)*dx #
            a2 = - inner(avg(nu*grad(y))*n('+'),jump(v1))*dS - inner(avg(grad(v1))*n('+'),jump(nu*y))*dS + 1/avg(h)*inner(outer(jump(gamma*y),n('+')),outer(jump(v1),n('+')))*dS + 2*avg(dot(v1,outer(y,beta)*n))*dS # interior Jump terms
            a3 = - inner(grad(y)*n,nu*v1)*ds - inner(grad(v1)*n,nu*y)*ds + 2/h*inner(gamma*outer(y,n),outer(v1,n))*ds + dot(v1,outer(y,beta)*n)*ds ## boundary terms
         
             # DG scheme formulation for adjoint
            a4 = inner(nu*grad(w),grad(v2))*dx + q*div(v2)*dx + phi2*div(w)*dx + q*d2*dx - c2*phi2*dx + (sigma+div_beta)*inner(w,v2)*dx - dot(y,v2)*dx + inner(w,grad(v2)*beta)*dx
            a5 = - inner(avg(nu*grad(w))*n('+'),jump(v2))*dS - inner(avg(grad(v2))*n('+'),jump(nu*w))*dS + 1/avg(h)*inner(outer(jump(gamma*w),n('+')),outer(jump(v2),n('+')))*dS - 2*avg(dot(v2,outer(w,beta)*n))*dS # interior Jump terms
            a6 = - inner(grad(w)*n,nu*v2)*ds - inner(grad(v2)*n,nu*w)*ds + 2*gamma/h*inner(outer(w,n),outer(v2,n))*ds - dot(v2,outer(w,beta)*n)*ds #  boundary terms
            a7 = 1/lam*(1-chi_A1-chi_B1)*w[0]*v3[0]*dx + 1/lam*(1-chi_A2-chi_B2)*w[1]*v3[1]*dx + inner(u,v3)*dx # variational inequality LHS

            L1 = dot(f,v1)*dx - dot(yd,v2)*dx;
            L2 = (-0.5*chi_A1*v3[0] - 0.5*chi_A2*v3[1] + 0.5*chi_B1*v3[0] + 0.5*chi_B2*v3[1])*dx
            # computing solution
            a = a1 + a2 + a3 + a4 + a5 + a6 + a7;       L = L1 + L2;        we = Function(W)
            solve(a == L, we, bc,solver_parameters={'linear_solver': 'mumps'})
            y_h , p_h , c1_h, w_h, q_h, c2_h, u_h = we.split(True)
            wyu = we.vector().get_local();      w1 = w_h.vector().get_local();      u1 = u_h.vector().get_local()
                
            w11 = [0]*W.sub(0).dim();       A = assemble(a);        AM = as_backend_type(A).mat()
            BhS = lil_matrix((W.sub(0).dim(), 2*nt), dtype=float)
            Dh = lil_matrix((2*nt, 2*nt), dtype=float)
            for cell in cells(mesh):
                t_n = cell.index();     cell_area = cell.volume();      element_edges = cell.entities(1)
                Dh[[2*t_n],[2*t_n]] = 1/cell_area;      Dh[[2*t_n+1],[2*t_n+1]] = 1/cell_area
                dof_w = W.sub(3).dofmap().cell_dofs(t_n);       dof_u = W.sub(6).dofmap().cell_dofs(t_n)

                for i in range(3):
                    w11[2*element_edges[i]]   = wyu[dof_w[2*i]];        w11[2*element_edges[i]+1] = wyu[dof_w[2*i+1]]
                    for j in range(2):
                        BhS[2 * element_edges[i], 2 * t_n + j] = AM[dof_u[j], dof_w[2 * i]]
                        BhS[2 * element_edges[i] + 1, 2 * t_n + j] = AM[dof_u[j], dof_w[2 * i + 1]]

            DhBht = Dh.dot(BhS.transpose())
            DBW = DhBht.dot(w11);       mu1 = -DBW - u1;        u0  = u1;       mu0 = mu1  # update mu0 to mu1 for the next iteration
        
    print("n=",n)
    #L2 and H1 error assemble
    W2 = VectorFunctionSpace(mesh,'P',1);       W3 = FunctionSpace(mesh,'P',1)
    y_E = interpolate(yex,W2);      w_E = interpolate(wex,W2);      u_E = interpolate(uex,W2)
    p_E = interpolate(pex,W3);      q_E = interpolate(qex,W3)
    L2_Ey = sqrt(assemble((y_E-y_h)**2*dx));        L2_Ep = sqrt(assemble((nu**(-1/2)*(p_E-p_h))**2*dx))
    L2_Ew = sqrt(assemble((w_E-w_h)**2*dx));        L2_Eq = sqrt(assemble((nu**(-1/2)*(q_E-q_h))**2*dx))
    L2_Eu = round(errornorm(uex, u_h, 'L2'),7)
    H1_Ey = sqrt(assemble((sqrt(nu)*grad(y_E-y_h))**2*dx + 1/avg(h)*(jump(gamma**(1/2)*outer(y_E-y_h,n)))**2*dS + 2/h*(gamma**(1/2)*outer(y_E-y_h,n))**2*ds + kappa*(y_E-y_h)**2*dx))
    H1_Ew = sqrt(assemble((sqrt(nu)*grad(w_E-w_h))**2*dx + 1/avg(h)*(jump(gamma**(1/2)*outer(w_E-w_h,n)))**2*dS + 2/h*(gamma**(1/2)*outer(w_E-w_h,n))**2*ds + kappa*(w_E-w_h)**2*dx))

    # Store errors
    L2Y.append(round(L2_Ey,11));    H1Y.append(round(H1_Ey,11));    L2P.append(round(L2_Ep,11));    L2W.append(round(L2_Ew,11));    H1W.append(round(H1_Ew,11))
    L2Q.append(round(L2_Eq,11));    L2U.append(round(L2_Eu,11));    TE.append(round(H1_Ey+H1_Ew+L2_Ep+L2_Eq+L2_Eu,11))

    # A posteriori estimator
    cell = triangle
    PL = FiniteElement('DG', cell, 1);      Mixed_element2 = MixedElement([PL,PL])
    PLA = FunctionSpace(mesh, Mixed_element2);      PP = FiniteElement('DG', cell, 0);      DG0 = FunctionSpace(mesh,PP)
    def min_value(a, b):
        return conditional(a < b, a, b)
    expr1 = h/sqrt(nu);     expr2 = 1/sqrt(kappa);      expr3 = avg(h)/sqrt(nu)
    f_h = interpolate(f,PLA);   yd_h = interpolate(yd,PLA);     y_hI = interpolate(y_h,PLA)
    beta_h = interpolate(beta,PLA);     sigma_h = 1
    wd = TestFunction(DG0);     rho_K = min_value(expr1,expr2);     rho_E = min_value(expr3,expr2)
    
    # internal, edge and trace residuals for state, adjoint and control
    IR_y = rho_K**2*(f_h + u_h + nu*div(grad(y_h)) - dot(beta_h,grad(y_h)) + grad(p_h) - sigma_h*y_h)**2*wd*dx
    ER_y = 0.5*(rho_E**(1/2)*jump(sqrt(nu)*(p_h*Identity(len(u_h))-nu*grad(y_h))*n))**2*jump(wd)*dS
    TR_y = 1/2*(ip/avg(h)*(jump(nu**(1/2)*outer(y_h,n)))**2 + kappa*avg(h)*(jump(outer(y_h,n)))**2 + avg(h)*(jump(nu**(-1/2)*outer(y_h,n)))**2)*jump(wd)*dS + (gamma/h*dot(y_h,y_h) + kappa*h*dot(y_h,y_h) + h*(nu**(-1/2)*y_h)**2)*wd*ds
    IR_w = rho_K**2*(y_h-yd_h+nu*div(grad(w_h))+ dot(beta_h,grad(w_h)) - grad(q_h) - sigma_h*w_h)**2*wd*dx
    ER_w = 0.5*(rho_E**(1/2)*jump(sqrt(nu)*(q_h*Identity(len(w_h))-nu*grad(w_h))*n))**2*jump(wd)*dS
    TR_w = 1/2*(ip/avg(h)*(jump(nu**(1/2)*outer(w_h,n)))**2 + kappa*avg(h)*(jump(outer(w_h,n)))**2 + avg(h)*(jump(nu**(-1/2)*outer(w_h,n)))**2)*jump(wd)*dS + (gamma/h*dot(w_h,w_h) + kappa*h*dot(w_h,w_h) + h*(nu**(-1/2)*w_h)**2)*wd*ds
    ER_u = h*h*inner(w_h+lam*u_h,w_h+lam*u_h)*wd*dx
    
    Residual_y = IR_y + TR_y + ER_w;        Residual_w = IR_w + TR_w + ER_w;        Residual_u = ER_u
    cell_residual = Function(DG0)
    assemble(Residual_y + Residual_w + Residual_u, tensor=cell_residual.vector())
    etat = cell_residual.vector().get_local();  eta_total = np.sqrt(np.sum(etat));  ETA.append(round(eta_total,7))
    
    ##Print all errors
    print("L2Y=",L2Y);      print("L2W=",L2W);      print("H1Y=",H1Y);      print("H1W=",H1W);      print("L2P=",L2P);      print("L2Q=",L2Q);
    print("L2U=",L2U);      print("ETA_A=",ETA);    print("TE_A=",TE);      print("DIM_A=",DIM_A)

    ## Convergence rates
    ##from math import log as ln  # (log is a dolfin name too - and logg :-)
    for i in range(1, len(L2P)):
        r1 = -2*round(ln(L2Y[i]/L2Y[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2);       r2 = -2*round(ln(H1Y[i]/H1Y[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2)
        r3 = -2*round(ln(L2P[i]/L2P[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2);       r4 = -2*round(ln(L2W[i]/L2W[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2)
        r5 = -2*round(ln(H1W[i]/H1W[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2);       r6 = -2*round(ln(L2Q[i]/L2Q[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2)
        r7 = -2*round(ln(L2U[i]/L2U[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2);       r11 = -2*round(ln(ETA[i]/ETA[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2)
        r15 = round(ETA[i]/TE[i],2);                                        r16 = -2*round(ln(ETA[i]/ETA[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2)
        r17 = -2*round(ln(TE[i]/TE[i-1])/ln(DIM_A[i]/DIM_A[i-1]),2);        r18 = round(ETA[i]/TE[i],2)
        print ("DIM_A={}, L2y= {}, H1y= {}, L2p= {}, L2w= {}, H1w= {}, L2q= {},L2u= {},Ri={},Ratio={},ETA={},IC={},TEC={},EFF={},".format(DIM_A[i], r1,r2, r3,r4,r5,r6,r7,r11,r15,ETA[i],r16,r17,r18))

end_time = time.time();     runtime = end_time - start_time
print("Total runtime: {:.2f} seconds".format(runtime))
