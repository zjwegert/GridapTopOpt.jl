using Gridap, Gridap.Geometry, Gridap.Adaptivity, Gridap.MultiField, Gridap.TensorValues, Gridap.CellData
using GridapEmbedded, GridapEmbedded.LevelSetCutters
using GridapSolvers, GridapSolvers.BlockSolvers, GridapSolvers.NonlinearSolvers
using GridapGmsh
using GridapDistributed, PartitionedArrays
using GridapTopOpt

write_dir = isassigned(ARGS, 1) ? parse(Float64,ARGS[1]) : "results/fsi/"
nprocs = isassigned(ARGS, 2) ? parse(Float64,ARGS[2]) : 1 # 4
linesearch = isassigned(ARGS, 3) ? parse(Float64,ARGS[3]) : "off"
γ = isassigned(ARGS, 4) ? parse(Float64,ARGS[4]) : 0.15
alpha = isassigned(ARGS, 5) ? parse(Float64,ARGS[5]) : 4.0
E1 = isassigned(ARGS, 6) ? parse(Float64,ARGS[6]) : 1.0
E2 = isassigned(ARGS, 7) ? parse(Float64,ARGS[7]) : 0.1
vf = isassigned(ARGS, 8) ? parse(Float64,ARGS[8]) : 0.035
γg = isassigned(ARGS, 9) ? parse(Float64,ARGS[9]) : 0.5

function main(model,geo_params,ranks,ls,γ,alpha,E1,E2,vf,γg,write_dir)
  # Output path
  path="$(write_dir)/FSI_LineSearch=$(ls)_γ=$(γ)_α=$(alpha)_E1=$(E1)_E2=$(E2)_vf=$(vf)_γg=$(γg)/"
  files_path = path*"data/"
  model_path = path*"model/"
  if i_am_main(ranks)
    mkpath(files_path); mkpath(model_path);
  end

  # Triangulation
  writevtk(model,model_path*"model")
  Ω_ls = Triangulation(model,tags=["Omega_ls"])
  Ω_NonDesign = Triangulation(model,tags=["Omega_NonDesign"])
  Ω_outside = Triangulation(model,tags=["Omega_outside"])
  hₕ = get_element_diameter_field(model)
  hmin = minimum(get_element_diameters(model))

  # Params
  max_steps = 1/hmin/10
  D = 2

  # Cut the background model
  reffe_scalar = ReferenceFE(lagrangian,Float64,1)
  V_φ = MultiFieldFESpace([TestFESpace(Ω_ls,reffe_scalar) for _ in 1:2])

  L,H,x0,l,w,a,b = geo_params
  f0((x,y),W,H) = max(2/W*abs(x-x0),1/(H/2+1)*abs(y-H/2+1))-1
  f1((x,y),q,r) = - cos(q*π*x)*cos(q*π*y)/q - r/q
  fholes((x,y),q,r) = max(f1((x,y),q,r),f1((x-1/q,y),q,r))
  lsf1(x) = fholes(x,17,0.3)
  lsf2(x) = fholes(x,17,0.5)
  φh = interpolate([lsf1,lsf2],V_φ)

  geo_wall = DiscreteGeometry(x->-1.0,Ω_NonDesign,name="φ_wall")
  geo_outside = DiscreteGeometry(x->1.0,Ω_outside,name="φ_outside")

  V_model = TestFESpace(model,reffe_scalar)
  wall_cf = CellField(x->-1.0,Ω_NonDesign)
  outside_wall_cf = CellField(x->1.0,Ω_outside)
  ls_cf = CellField(x->1.0,Ω_ls)
  φh_wall = interpolate(wall_cf+ls_cf+outside_wall_cf,V_model)

  # Check LS
  GridapTopOpt.correct_ls!(φh)

  ## Triangulations and measures
  order = 1
  degree = 2*order;
  dΩ_ls = Measure(Ω_ls,2order)

  evolve_ls = LUSolver()
  reinit_nls = NewtonSolver(LUSolver();maxiter=20,rtol=1.e-14,verbose=i_am_main(ranks))

  reinits = [StabilisedReinitialiser(V_φ[i],dΩ_ls,hₕ;stabilisation_method=ArtificialViscosity(0.75),nls=reinit_nls) for i in 1:2]
  evos = [CutFEMEvolver(V_φ[i],dΩ_ls,hₕ;max_steps,γg,ode_ls=evolve_ls) for i in 1:2]
  ls_evo = MultiLevelSetEvolution(evos,reinits,V_φ;reuse_cache=true);
  reinit!(ls_evo,φh)

  function compute_geo(φh1,φh2)
    geo1 = DiscreteGeometry(φh1,model,name="φ1")
    geo2 = DiscreteGeometry(φh2,model,name="φ2")
    setdiff_geo1_geo2 = setdiff(geo1,geo2,name="Ω1")
    outside_geo1_geo2 = !(union(geo1,geo2),name="Ω4")
    Ωf_ls = union(setdiff_geo1_geo2,outside_geo1_geo2,name="Ωf_ls")
    Ωs1_ls = setdiff(geo2,geo1,name="Ωs1_ls")
    Ωs2_ls = intersect(geo1,geo2,name="Ωs2_ls")
    Ωf = setdiff(Ωf_ls ∪ geo_outside, geo_wall, name="Ωf")
    Ωs1 = setdiff(setdiff(Ωs1_ls,geo_wall),Ωf,name="Ωs1")
    Ωs2 = setdiff(union(Ωs2_ls,geo_wall),Ωf,name="Ωs2")
    geo = Ωf ∪ Ωs1 ∪ Ωs2
    return cut(model,geo), cut_facets(model,geo)
  end

  Ω = EmbeddedCollection(model,φh;compute_cut=false) do φh
    φh1, φh2 = φh
    cutgeo, cutgeo_facets = compute_geo(φh1,φh2)
    # Physical triangulations
    Ωs1 = Triangulation(cutgeo,"Ωs1")
    Ωs2 = Triangulation(cutgeo,"Ωs2")
    Ωf = Triangulation(cutgeo,"Ωf")
    Γ_s1s2 = EmbeddedBoundary(cutgeo,"Ωs1","Ωs2")
    Γ_s1f = EmbeddedBoundary(cutgeo,"Ωs1","Ωf")
    Γ_s2f = EmbeddedBoundary(cutgeo,"Ωs2","Ωf")
    Γ_s1_fout = SkeletonTriangulation(Interface(Ω_ls,Ω_outside),cutgeo_facets,PHYSICAL_IN,get_geometry(get_geometry(cutgeo),"Ωs1"))
    Γ_s2_fout = SkeletonTriangulation(Interface(Ω_ls,Ω_outside),cutgeo_facets,PHYSICAL_IN,get_geometry(get_geometry(cutgeo),"Ωs2"))
    Γ_s1_f_wall_out = SkeletonTriangulation(Interface(Ω_NonDesign,Ω_outside),cutgeo_facets,PHYSICAL_IN,get_geometry(get_geometry(cutgeo),"Ωs1"))
    Γ_s2_f_wall_out = SkeletonTriangulation(Interface(Ω_NonDesign,Ω_outside),cutgeo_facets,PHYSICAL_IN,get_geometry(get_geometry(cutgeo),"Ωs2"))
    Γ_s_f_wall_ls = SkeletonTriangulation(Interface(Ω_NonDesign,Ω_ls),cutgeo_facets,PHYSICAL_IN,get_geometry(get_geometry(cutgeo),"Ωf_ls"))
    Γ_s1_s2_wall_ls = SkeletonTriangulation(Interface(Ω_ls,Ω_NonDesign),cutgeo_facets,PHYSICAL_IN,get_geometry(get_geometry(cutgeo),"Ωs1_ls"))
    # Ghost triangulations
    Γg_s1 = GhostSkeleton(cutgeo,"Ωs1")
    Γg_s2 = GhostSkeleton(cutgeo,"Ωs2")
    Γg_f = GhostSkeleton(cutgeo,"Ωf")
    # Active triangulations
    Ωs1_act = Triangulation(cutgeo,ACTIVE,"Ωs1")
    Ωs2_act = Triangulation(cutgeo,ACTIVE,"Ωs2")
    Ωf_act = Triangulation(cutgeo,ACTIVE,"Ωf")
    # Cut facets
    Γi = SkeletonTriangulation(cutgeo_facets,ACTIVE,"Ωf")
    # Isolated volumes
    φh1_ext = interpolate(φh[1]+wall_cf+outside_wall_cf,V_model)
    φh2_ext = interpolate(φh[2]+wall_cf+outside_wall_cf,V_model)
    φ1 = get_free_dof_values(φh1_ext)
    φ2 = get_free_dof_values(φh2_ext)
    φ_wall = get_free_dof_values(φh_wall)
    φ_Ωs1orΩs2 = min.(max.(-φ1,φ2),max.(φ1,φ2),φ_wall);
    # φ_Ωs1orΩs2_cv = map(get_cell_dof_values,local_views(FEFunction(V_model,φ_Ωs1orΩs2)))
    φ_Ωs1orΩs2_cv = get_cell_dof_values(FEFunction(V_model,φ_Ωs1orΩs2))
    ψ_s,_ = get_isolated_volumes_mask_polytopal(model,φ_Ωs1orΩs2_cv,["Gamma_s_D","Gamma_Bottom"])
    φ_Ωf = max.(min.(max.(-φ1,-φ2),max.(φ1,-φ2)),-φ_wall);
    # φ_Ωf_cv = map(get_cell_dof_values,local_views(FEFunction(V_model,φ_Ωf)))
    φ_Ωf_cv = get_cell_dof_values(FEFunction(V_model,φ_Ωf))
    ψ_f,_ = get_isolated_volumes_mask_polytopal(model,φ_Ωf_cv,["Gamma_f_D",])
    (;
      :Ωf  => Ωf, :Ωf_act => Ωf_act, :dΩf => Measure(Ωf,degree),
      :Ωs1  => Ωs1, :Ωs1_act => Ωs1_act, :dΩs1 => Measure(Ωs1,degree),
      :Ωs2  => Ωs2, :Ωs2_act => Ωs2_act, :dΩs2 => Measure(Ωs2,degree),
      :Γ_s1s2 => Γ_s1s2, :dΓ_s1s2 => Measure(Γ_s1s2,degree), :n_Γ_s1s2 => get_normal_vector(Γ_s1s2),
      :Γ_s1f => Γ_s1f, :dΓ_s1f => Measure(Γ_s1f,degree), :n_Γ_s1f => get_normal_vector(Γ_s1f),
      :Γ_s2f => Γ_s2f, :dΓ_s2f => Measure(Γ_s2f,degree), :n_Γ_s2f => get_normal_vector(Γ_s2f),
      :Γ_s1_fout => Γ_s1_fout, :dΓ_s1_fout => Measure(Γ_s1_fout,degree), :n_Γ_s1_fout => get_normal_vector(Γ_s1_fout),
      :Γ_s2_fout => Γ_s2_fout, :dΓ_s2_fout => Measure(Γ_s2_fout,degree), :n_Γ_s2_fout => get_normal_vector(Γ_s2_fout),
      :Γ_s1_f_wall_out => Γ_s1_f_wall_out, :dΓ_s1_f_wall_out => Measure(Γ_s1_f_wall_out,degree), :n_Γ_s1_f_wall_out => get_normal_vector(Γ_s1_f_wall_out),
      :Γ_s2_f_wall_out => Γ_s2_f_wall_out, :dΓ_s2_f_wall_out => Measure(Γ_s2_f_wall_out,degree), :n_Γ_s2_f_wall_out => get_normal_vector(Γ_s2_f_wall_out),
      :Γ_s_f_wall_ls => Γ_s_f_wall_ls, :dΓ_s_f_wall_ls => Measure(Γ_s_f_wall_ls,degree), :n_Γ_s_f_wall_ls => get_normal_vector(Γ_s_f_wall_ls),
      :Γ_s1_s2_wall_ls => Γ_s1_s2_wall_ls, :dΓ_s1_s2_wall_ls => Measure(Γ_s1_s2_wall_ls,degree), :n_Γ_s1_s2_wall_ls => get_normal_vector(Γ_s1_s2_wall_ls),
      :Γi => Γi, :dΓi => Measure(Γi,degree), :n_Γi => get_normal_vector(Γi),
      :Γg_f => Γg_f, :dΓg_f => Measure(Γg_f,degree), :n_Γg_f => get_normal_vector(Γg_f),
      :Γg_s1 => Γg_s1, :dΓg_s1 => Measure(Γg_s1,degree), :n_Γg_s1 => get_normal_vector(Γg_s1),
      :Γg_s2 => Γg_s2, :dΓg_s2 => Measure(Γg_s2,degree), :n_Γg_s2 => get_normal_vector(Γg_s2),
      :ψ_s => ψ_s, :ψ_f => ψ_f
    )
  end
  writevtk(Ω.Ωf,files_path*"Ωf")
  writevtk(Ω.Ωs1,files_path*"Ωs1")
  writevtk(Ω.Ωs2,files_path*"Ωs2")
  writevtk(Ω.Ωf_act,files_path*"Ωf_act")
  writevtk(Ω.Ωs1_act,files_path*"Ωs1_act")
  writevtk(Ω.Ωs2_act,files_path*"Ωs2_act")
  writevtk(Ω.Γ_s1s2,files_path*"Γ_s1s2",cellfields=["n_Γ_s1s2"=>Ω.n_Γ_s1s2])
  writevtk(Ω.Γ_s1f,files_path*"Γ_s1f",cellfields=["n_Γ_s1f"=>Ω.n_Γ_s1f])
  writevtk(Ω.Γ_s2f,files_path*"Γ_s2f",cellfields=["n_Γ_s2f"=>Ω.n_Γ_s2f])
  writevtk(Ω.Γ_s1_fout,files_path*"Γ_s1_fout",cellfields=["n_Γ_s1_fout"=>Ω.n_Γ_s1_fout.plus])
  writevtk(Ω.Γ_s2_fout,files_path*"Γ_s2_fout",cellfields=["n_Γ_s2_fout"=>Ω.n_Γ_s2_fout.plus])
  writevtk(Ω.Γ_s1_f_wall_out,files_path*"Γ_s1_f_wall_out",cellfields=["n_Γ_s1_f_wall_out"=>Ω.n_Γ_s1_f_wall_out.plus])
  writevtk(Ω.Γ_s2_f_wall_out,files_path*"Γ_s2_f_wall_out",cellfields=["n_Γ_s2_f_wall_out"=>Ω.n_Γ_s2_f_wall_out.plus])
  writevtk(Ω.Γ_s_f_wall_ls,files_path*"Γ_s_f_wall_ls",cellfields=["n_Γ_s_f_wall_ls"=>Ω.n_Γ_s_f_wall_ls.plus])
  writevtk(Ω.Γ_s1_s2_wall_ls,files_path*"Γ_s1_s2_wall_ls",cellfields=["n_Γ_s1_s2_wall_ls"=>Ω.n_Γ_s1_s2_wall_ls.plus])
  writevtk(Ω.Γi,files_path*"Γi",cellfields=["n_Γi"=>Ω.n_Γi.plus])
  writevtk(Ω.Γg_f,files_path*"Γg_f",cellfields=["n_Γg_f"=>Ω.n_Γg_f.plus])
  writevtk(Ω.Γg_s1,files_path*"Γg_s1",cellfields=["n_Γg_s1"=>Ω.n_Γg_s1.plus])
  writevtk(Ω.Γg_s2,files_path*"Γg_s2",cellfields=["n_Γg_s2"=>Ω.n_Γg_s2.plus])
  writevtk(Ω_ls,files_path*"ψ_ss",cellfields=["ψ_s"=>Ω.ψ_s,"ψ_f"=>Ω.ψ_f])
  writevtk(Ω_ls,files_path*"φ_ls",cellfields=["φ1"=>φh[1],"φ2"=>φh[2],"|∇φ1|"=>norm ∘ (∇(φh[1])),"|∇φ2|"=>norm ∘ (∇(φh[2]))])
  # error("Finished writing VTK files.")

  ### Weak form
  ## Fluid
  uin(x) = VectorValue(16x[2]*(H-x[2]),0.0)
  # Properties
  μ = 1

  # Stabilization parameters
  α_Nu = 100
  α_u  = 0.1
  α_p  = 0.25

  γ_Nu(h) = α_Nu*μ/h
  γ_u(h) = α_u*μ*h
  γ_p(h) = α_p*h/μ
  k_p    = 1.0 # (Villanueva and Maute, 2017)
  γ_Nu_h = γ_Nu ∘ hₕ
  γ_u_h = mean(γ_u ∘ hₕ)
  γ_p_h = mean(γ_p ∘ hₕ)

  # Terms
  Π(f,n) = change_domain(f,get_triangulation(n),DomainStyle(f))
  _is_skel(trian::SkeletonTriangulation) = true
  _is_skel(trian::GridapDistributed.DistributedTriangulation) = all(_is_skel,local_views(trian))
  _is_skel(trian) = false

  _I = one(SymTensorValue{D,Float64})
  σf(u,p) = 2μ*ε(u) - p*_I
  a_Ω(∇u,∇v) = μ*(∇u ⊙ ∇v)
  b_Ω(div_v,p) = -p*(div_v)
  ab_Γ((u,p),(v,q),n,γ_Nu=γ_Nu_h) = n ⋅ ( - μ*(∇(u) ⋅ v + ∇(v) ⋅ u) + v*p + u*q) + γ_Nu*(u⋅v)
  ju(∇u,∇v) = γ_u_h*(jump(Ω.n_Γg_f ⋅ ∇u) ⋅ jump(Ω.n_Γg_f ⋅ ∇v))
  jp(p,q) = γ_p_h*(jump(p) * jump(q))
  v_ψ(p,q) = k_p * Ω.ψ_f*p*q

  function a_fluid((u,p),(v,q),φ)
    ∇u = ∇(u); ∇v = ∇(v);
    div_u = ∇⋅u; div_v = ∇⋅v
    n_Γ_s1f = -get_normal_vector(Ω.Γ_s1f)
    n_Γ_s2f = -get_normal_vector(Ω.Γ_s2f)
    return ∫(a_Ω(∇u,∇v) + b_Ω(div_v,p) + b_Ω(div_u,q) + v_ψ(p,q))Ω.dΩf +
      ∫(ab_Γ((u,p),(v,q),n_Γ_s1f))Ω.dΓ_s1f +
      ∫(ab_Γ((u,p),(v,q),n_Γ_s2f))Ω.dΓ_s2f +
      ∫(ab_Γ((u.⁻,p.⁻),(v.⁻,q.⁻),Ω.n_Γ_s1_fout.⁻,γ_Nu_h.⁻))Ω.dΓ_s1_fout +
      ∫(ab_Γ((u.⁻,p.⁻),(v.⁻,q.⁻),Ω.n_Γ_s2_fout.⁻,γ_Nu_h.⁻))Ω.dΓ_s2_fout +
      ∫(ab_Γ((u.⁻,p.⁻),(v.⁻,q.⁻),Ω.n_Γ_s1_f_wall_out.⁻,γ_Nu_h.⁻))Ω.dΓ_s1_f_wall_out +
      ∫(ab_Γ((u.⁻,p.⁻),(v.⁻,q.⁻),Ω.n_Γ_s2_f_wall_out.⁻,γ_Nu_h.⁻))Ω.dΓ_s2_f_wall_out +
      ∫(ab_Γ((u.⁻,p.⁻),(v.⁻,q.⁻),Ω.n_Γ_s_f_wall_ls.⁻,γ_Nu_h.⁻))Ω.dΓ_s_f_wall_ls +
      ∫(ju(∇u,∇v))Ω.dΓg_f - ∫(jp(p,q))Ω.dΓi
  end

  l_fluid((v,q),φ) =  ∫(0q)Ω.dΩf

  ## Structure
  # Material parameters
  function lame_parameters(E,ν)
    λ = (E*ν)/((1+ν)*(1-2*ν))
    μ = E/(2*(1+ν))
    (λ, μ)
  end
  λs1, μs1 = lame_parameters(E1,0.3)
  λs2, μs2 = lame_parameters(E2,0.3)
  σ1(ε) = λs1*tr(ε)*one(ε) + 2*μs1*ε
  σ2(ε) = λs2*tr(ε)*one(ε) + 2*μs2*ε
  # Stabilization
  α_Gd = 1e-3
  k_d = 1.0
  γ_Gd1(h) = α_Gd*(λs1 + μs1)*h^3
  γ_Gd2(h) = α_Gd*(λs2 + μs2)*h^3
  γ_Gd1_h = mean(γ_Gd1 ∘ hₕ)
  γ_Gd2_h = mean(γ_Gd2 ∘ hₕ)
  # Jumps
  _λ(h) = 10^2/h*max(λs1 + μs1, λs2 + μs2)
  λ = _λ ∘ hₕ
  w1 = E2/(E1 + E2)
  w2 = E1/(E1 + E2)
  jump_u(u1,u2,n) = Π(u1,n) - Π(u2,n)
  mean_t(u1,u2,n) = w1*Π(σ1 ∘ ε(u1),n) + w2*Π(σ2 ∘ ε(u2),n)
  # Terms
  a_s1_Ω(d,s) = ε(s) ⊙ (σ1 ∘ ε(d))
  a_s2_Ω(d,s) = ε(s) ⊙ (σ2 ∘ ε(d))
  j_s_k1(d,s) = γ_Gd1_h*(jump(Ω.n_Γg_s1 ⋅ ∇(s)) ⋅ jump(Ω.n_Γg_s1 ⋅ ∇(d)))
  j_s_k2(d,s) = γ_Gd2_h*(jump(Ω.n_Γg_s2 ⋅ ∇(s)) ⋅ jump(Ω.n_Γg_s2 ⋅ ∇(d)))
  v_s_ψ(d,s) = (k_d*Ω.ψ_s)*(d⋅s) # Isolated volume term
  j_s_Γ((d1,d2),(s1,s2),n_s1s2,λ_h=(_is_skel(get_triangulation(n_s1s2)) ? mean(λ) : λ)) =
    Π(λ_h,n_s1s2)*jump_u(s1,s2,n_s1s2)⋅jump_u(d1,d2,n_s1s2) -
    n_s1s2⋅mean_t(d1,d2,n_s1s2)⋅jump_u(s1,s2,n_s1s2) -
    n_s1s2⋅mean_t(s1,s2,n_s1s2)⋅jump_u(d1,d2,n_s1s2)
  l_s_Γ(s,(u,p),n,ψ_s=Ω.ψ_s) = -(1-Π(ψ_s,n))*((n ⋅ Π(σf(u,p),n)) ⋅ Π(s,n))

  function a_solid((d1,d2),(s1,s2),(u,p,φ))
    n_Γ_s1s2 = get_normal_vector(Ω.Γ_s1s2)
    return ∫(a_s1_Ω(d1,s1))Ω.dΩs1 + ∫(a_s2_Ω(d2,s2))Ω.dΩs2 +
      ∫(j_s_Γ((d1,d2),(s1,s2),n_Γ_s1s2))Ω.dΓ_s1s2 +
      ∫(j_s_Γ((d1.⁺,d2.⁻),(s1.⁺,s2.⁻),Ω.n_Γ_s1_s2_wall_ls.⁺))Ω.dΓ_s1_s2_wall_ls +
      ∫(j_s_k1(d1,s1))Ω.dΓg_s1 + ∫(j_s_k2(d2,s2))Ω.dΓg_s2 +
      ∫(v_s_ψ(d1,s1))Ω.dΩs1 + ∫(v_s_ψ(d2,s2))Ω.dΩs2
  end
  function l_solid((s1,s2),(u,p,φ))
    n_Γ_s1f = -get_normal_vector(Ω.Γ_s1f)
    n_Γ_s2f = -get_normal_vector(Ω.Γ_s2f)
    return ∫(l_s_Γ(s1,(u,p),n_Γ_s1f))Ω.dΓ_s1f +
      ∫(l_s_Γ(s2,(u,p),n_Γ_s2f))Ω.dΓ_s2f +
      ∫(l_s_Γ(s1.⁺,(u.⁻,p.⁻),Ω.n_Γ_s1_fout.⁻,Ω.ψ_s.⁺))Ω.dΓ_s1_fout +
      ∫(l_s_Γ(s2.⁺,(u.⁻,p.⁻),Ω.n_Γ_s2_fout.⁻,Ω.ψ_s.⁺))Ω.dΓ_s2_fout +
      ∫(l_s_Γ(s1.⁺,(u.⁻,p.⁻),Ω.n_Γ_s1_f_wall_out.⁻,Ω.ψ_s.⁺))Ω.dΓ_s1_f_wall_out +
      ∫(l_s_Γ(s2.⁺,(u.⁻,p.⁻),Ω.n_Γ_s2_f_wall_out.⁻,Ω.ψ_s.⁺))Ω.dΓ_s2_f_wall_out +
      ∫(l_s_Γ(s2.⁺,(u.⁻,p.⁻),Ω.n_Γ_s_f_wall_ls.⁻,Ω.ψ_s.⁺))Ω.dΓ_s_f_wall_ls
  end

  # Setup spaces
  reffe_u = ReferenceFE(lagrangian,VectorValue{D,Float64},order)
  reffe_p = ReferenceFE(lagrangian,Float64,order-1)
  reffe_d = ReferenceFE(lagrangian,VectorValue{D,Float64},order)

  update_collection!(Ω,φh)
  # Test spaces
  V = TestFESpace(Ω.Ωf_act,reffe_u,conformity=:H1,dirichlet_tags=["Gamma_f_D","Gamma_Top","Gamma_Bottom","Gamma_s_D"])
  Q = TestFESpace(Ω.Ωf_act,reffe_p,conformity=:L2)
  T1 = TestFESpace(Ω.Ωs1_act,reffe_d,conformity=:H1,dirichlet_tags=["Gamma_s_D","Gamma_Bottom"])
  T2 = TestFESpace(Ω.Ωs2_act,reffe_d,conformity=:H1,dirichlet_tags=["Gamma_s_D","Gamma_Bottom"])
  T = MultiFieldFESpace([T1,T2])
  # Trial spaces
  U = TrialFESpace(V,[uin,VectorValue(0.0,0.0),VectorValue(0.0,0.0),VectorValue(0.0,0.0)])
  P = TrialFESpace(Q)
  R1 = TrialFESpace(T1)
  R2 = TrialFESpace(T2)
  R = MultiFieldFESpace([R1,R2])
  # Multifield spaces
  UP = MultiFieldFESpace([U,P])
  VQ = MultiFieldFESpace([V,Q])

  op_fluid = AffineFEOperator((x,y)->a_fluid(x,y,φh),y->l_fluid(y,φh),UP,VQ)
  uh,ph = solve(op_fluid)
  op_struct = AffineFEOperator((x,y)->a_solid(x,y,(uh,ph,φh)),y->l_solid(y,(uh,ph,φh)),R,T)
  dh = solve(op_struct)

  writevtk(Ω.Ωf,path*"Ωf_solution",cellfields=["u"=>uh,"p"=>ph])
  writevtk(Ω.Ωs1,path*"Ωs1_solution",cellfields=["d"=>dh[1]])
  writevtk(Ω.Ωs2,path*"Ωs2_solution",cellfields=["d"=>dh[2]])
  nothing
end

## Run
function build_model(mesh_path,ranks=nothing;L=1.0,H=0.5,x0=0.5,l=0.4,w=0.015,a=0.3,b=0.015)
  geo_params = (;L,H,x0,l,w,a,b)
  if isnothing(ranks)
    model = GmshDiscreteModel(mesh_path)
  else
    model = GmshDiscreteModel(ranks,mesh_path)
  end
  model = UnstructuredDiscreteModel(model)
  return model, geo_params
end

# with_mpi() do distribute
  ranks = nothing#distribute(LinearIndices((nprocs,)))
  model, geo_params = build_model((@__DIR__)*"/Meshes/FSI.msh",ranks)
  main(model, geo_params, ranks, linesearch, γ, alpha, E1, E2, vf, γg, write_dir)
# end