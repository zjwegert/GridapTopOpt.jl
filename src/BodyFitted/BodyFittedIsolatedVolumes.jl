function get_isolated_volumes_mask_bodyfitted(model::DiscreteModel{Dc}, dirichlet_tags, in_tags, out_tags) where Dc
  trian = Triangulation(model)
  face_labeling = get_face_labeling(model)
  in_faces = get_face_mask(face_labeling,in_tags,Dc)
  out_faces = get_face_mask(face_labeling,out_tags,Dc)
  cell_to_state = Int8.(map(c -> in_faces[c] ? -1 : out_faces[c] ? 1 : 0, 1:num_cells(model)))
  cell_to_color, color_to_group = tag_disconnected_volumes(model,cell_to_state; groups = (-1,1,0))
  cell_to_bgcell = 1:num_cells(model)

  data_IN = generate_mask(model,dirichlet_tags,cell_to_bgcell,cell_to_color,color_to_group,1)
  cf_IN = CellField(data_IN,trian)

  data_OUT = generate_mask(model,dirichlet_tags,cell_to_bgcell,cell_to_color,color_to_group,2)
  cf_OUT = CellField(data_OUT,trian)

  return cf_IN, cf_OUT
end

function get_isolated_volumes_mask_bodyfitted(model::DistributedDiscreteModel, dirichlet_tags, in_tags, out_tags)
  @error "Not implemented yet! TODO"
end