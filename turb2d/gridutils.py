"""Utility functions for landlab grids
"""

import numpy as np
import xarray as xr
import pathlib
from . import _links as links
from .cip import cubic_interp_1d, rcubic_interp_1d, update_gradient


def set_up_neighbor_arrays(tc):
    """Create and initialize link neighbor arrays.

    Set up arrays of neighboring horizontal and vertical nodes that are
    needed for CIP solution.
    """

    # Find the neighbor nodes
    tc.core_nodes = tc.grid.core_nodes
    neighbor_nodes = tc.grid.adjacent_nodes_at_node.copy()
    tc.node_east = neighbor_nodes[:, 0]
    tc.node_north = neighbor_nodes[:, 1]
    tc.node_west = neighbor_nodes[:, 2]
    tc.node_south = neighbor_nodes[:, 3]

    # Find the neighbor links
    tc.active_links = tc.grid.active_links
    neighbor_links = links.neighbors_at_link(
        tc.grid.shape, np.arange(tc.grid.number_of_links)
    ).copy()
    tc.link_east = neighbor_links[:, 0]
    tc.link_north = neighbor_links[:, 1]
    tc.link_west = neighbor_links[:, 2]
    tc.link_south = neighbor_links[:, 3]

    # Find links connected to nodes, and nodes connected to links
    tc.east_link_at_node = tc.grid.links_at_node[:, 0].copy()
    tc.north_link_at_node = tc.grid.links_at_node[:, 1].copy()
    tc.west_link_at_node = tc.grid.links_at_node[:, 2].copy()
    tc.south_link_at_node = tc.grid.links_at_node[:, 3].copy()
    tc.east_link_at_node[tc.east_link_at_node == -1] = tc.west_link_at_node[
        tc.east_link_at_node == -1
    ]
    tc.west_link_at_node[tc.west_link_at_node == -1] = tc.east_link_at_node[
        tc.west_link_at_node == -1
    ]
    tc.north_link_at_node[tc.north_link_at_node == -1] = tc.south_link_at_node[
        tc.north_link_at_node == -1
    ]
    tc.south_link_at_node[tc.south_link_at_node == -1] = tc.north_link_at_node[
        tc.south_link_at_node == -1
    ]
    tc.west_node_at_horizontal_link = tc.grid.nodes_at_link[:, 0].copy()
    tc.east_node_at_horizontal_link = tc.grid.nodes_at_link[:, 1].copy()
    tc.south_node_at_vertical_link = tc.grid.nodes_at_link[:, 0].copy()
    tc.north_node_at_vertical_link = tc.grid.nodes_at_link[:, 1].copy()

    # nodes indicating outside of grids
    tc.node_east[tc.grid.nodes_at_right_edge] = tc.grid.nodes_at_right_edge
    tc.node_west[tc.grid.nodes_at_left_edge] = tc.grid.nodes_at_left_edge
    tc.node_north[tc.grid.nodes_at_top_edge] = tc.grid.nodes_at_top_edge
    tc.node_south[tc.grid.nodes_at_bottom_edge] = tc.grid.nodes_at_bottom_edge

    # Find obliquely neighbor vertical links from horizontal links
    # and obliquely neighbor horizontal links from vertical links
    tc.vertical_link_NE = tc.north_link_at_node[tc.east_node_at_horizontal_link]
    tc.vertical_link_SE = tc.south_link_at_node[tc.east_node_at_horizontal_link]
    tc.vertical_link_NW = tc.north_link_at_node[tc.west_node_at_horizontal_link]
    tc.vertical_link_SW = tc.south_link_at_node[tc.west_node_at_horizontal_link]
    tc.horizontal_link_NE = tc.east_link_at_node[tc.north_node_at_vertical_link]
    tc.horizontal_link_SE = tc.east_link_at_node[tc.south_node_at_vertical_link]
    tc.horizontal_link_NW = tc.west_link_at_node[tc.north_node_at_vertical_link]
    tc.horizontal_link_SW = tc.west_link_at_node[tc.south_node_at_vertical_link]

    # Once the neighbor arrays are set up, we change the flag to True!
    tc.neighbor_flag = True


def update_up_down_links_and_nodes(tc):
    """update location of upcurrent and downcurrent
    nodes and links
    """

    find_horizontal_up_down_nodes(
        tc, tc.u_node, out_up=tc.horizontal_up_nodes, out_down=tc.horizontal_down_nodes
    )

    find_vertical_up_down_nodes(
        tc, tc.v_node, out_up=tc.vertical_up_nodes, out_down=tc.vertical_down_nodes
    )

    # Mark missing upstream samples only for nodal advection. _run_cip
    # falls back to the available axes when a face blocks the stencil.
    for up, ends in zip((tc.horizontal_up_nodes, tc.vertical_up_nodes), tc.blocked_faces):
        left, right = ends.T
        up[left[up[left] == right]] = -1
        up[right[up[right] == left]] = -1

    find_horizontal_up_down_links(
        tc, tc.u, out_up=tc.horizontal_up_links, out_down=tc.horizontal_down_links
    )

    find_vertical_up_down_links(
        tc, tc.v, out_up=tc.vertical_up_links, out_down=tc.vertical_down_links
    )


def map_values(
    tc,
    h=None,
    dhdx=None,
    dhdy=None,
    u=None,
    dudx=None,
    dudy=None,
    v=None,
    dvdx=None,
    dvdy=None,
    Ch_i=None,
    dChdx_i=None,
    dChdy_i=None,
    Ch=None,
    eta=None,
    h_link=None,
    u_node=None,
    v_node=None,
    Ch_link_i=None,
    Ch_link=None,
    U=None,
    U_node=None,
    Kh=None,
    Cf_link=None,
    Cf_node=None,
):
    """map parameters at nodes to links, and those at links to nodes"""
    map_links_to_nodes(
        tc,
        u=u,
        dudx=dudx,
        dudy=dudy,
        v=v,
        dvdx=dvdx,
        dvdy=dvdy,
        Cf_link=Cf_link,
        u_node=u_node,
        v_node=v_node,
        U=U,
        U_node=U_node,
        Cf_node=Cf_node,
        Kh=Kh,
    )
    map_nodes_to_links(
        tc,
        h=h,
        dhdx=dhdx,
        dhdy=dhdy,
        Ch_i=Ch_i,
        dChdx_i=dChdx_i,
        dChdy_i=dChdy_i,
        Ch=Ch,
        eta=eta,
        h_link=h_link,
        Ch_link_i=Ch_link_i,
        Ch_link=Ch_link,
    )


def _hermite_midpoint(f, gradient, left, right, spacing):
    """Evaluate a two-endpoint cubic at its midpoint, bounded by the endpoints."""
    lo, hi = f[left], f[right]
    midpoint = 0.5 * (lo + hi) + spacing / 8.0 * (gradient[left] - gradient[right])
    return np.clip(midpoint, np.minimum(lo, hi), np.maximum(lo, hi))


def map_links_to_nodes(
    tc,
    u=None,
    dudx=None,
    dudy=None,
    v=None,
    dvdx=None,
    dvdy=None,
    Cf_link=None,
    u_node=None,
    v_node=None,
    U=None,
    U_node=None,
    Cf_node=None,
    Kh=None,
):
    """map parameters at links to nodes"""
    dry_links = tc.dry_links
    dry_nodes = tc.dry_nodes
    wet_pwet_nodes = tc.wet_pwet_nodes
    wet_pwet_links = tc.wet_pwet_links
    wet_pwet_vertical_links = tc.wet_pwet_vertical_links
    wet_pwet_horizontal_links = tc.wet_pwet_horizontal_links
    horizontal_link_NE = tc.horizontal_link_NE[wet_pwet_vertical_links]
    horizontal_link_NW = tc.horizontal_link_NW[wet_pwet_vertical_links]
    horizontal_link_SE = tc.horizontal_link_SE[wet_pwet_vertical_links]
    horizontal_link_SW = tc.horizontal_link_SW[wet_pwet_vertical_links]
    vertical_link_NE = tc.vertical_link_NE[wet_pwet_horizontal_links]
    vertical_link_NW = tc.vertical_link_NW[wet_pwet_horizontal_links]
    vertical_link_SE = tc.vertical_link_SE[wet_pwet_horizontal_links]
    vertical_link_SW = tc.vertical_link_SW[wet_pwet_horizontal_links]
    north_link_at_node = tc.north_link_at_node[wet_pwet_nodes]
    south_link_at_node = tc.south_link_at_node[wet_pwet_nodes]
    east_link_at_node = tc.east_link_at_node[wet_pwet_nodes]
    west_link_at_node = tc.west_link_at_node[wet_pwet_nodes]

    # set velocity zero at dry links and nodes
    if u is not None:
        u[dry_links] = 0
    if v is not None:
        v[dry_links] = 0
    if u_node is not None:
        u_node[dry_nodes] = 0
    if v_node is not None:
        v_node[dry_nodes] = 0
    if dudx is not None:
        dudx[dry_links] = 0
    if dudy is not None:
        dudy[dry_links] = 0
    if dvdx is not None:
        dvdx[dry_links] = 0
    if dvdy is not None:
        dvdy[dry_links] = 0
    if Kh is not None:
        Kh[dry_links] = 0

    # Map values of horizontal links to vertical links, and
    # values of vertical links to horizontal links.
    # Horizontal velocity is only updated at horizontal links,
    # and vertical velocity is updated at vertical links during
    # CIP procedures. Therefore we need to map those values each other.
    if u is not None:
        u[wet_pwet_vertical_links] = (
            u[horizontal_link_NE]
            + u[horizontal_link_NW]
            + u[horizontal_link_SE]
            + u[horizontal_link_SW]
        ) / 4.0
    if v is not None:
        v[wet_pwet_horizontal_links] = (
            v[vertical_link_NE]
            + v[vertical_link_NW]
            + v[vertical_link_SE]
            + v[vertical_link_SW]
        ) / 4.0

    # Calculate composite velocity at links
    if (U is not None) and (u is not None) and (v is not None):
        U[wet_pwet_links] = np.sqrt(u[wet_pwet_links] ** 2 + v[wet_pwet_links] ** 2)

    if (u is not None) and (u_node is not None):
        map_mean_of_links_to_node(
            u,
            wet_pwet_nodes,
            north_link_at_node,
            south_link_at_node,
            east_link_at_node,
            west_link_at_node,
            out=u_node,
        )
    if (v is not None) and (v_node is not None):
        map_mean_of_links_to_node(
            v,
            wet_pwet_nodes,
            north_link_at_node,
            south_link_at_node,
            east_link_at_node,
            west_link_at_node,
            out=v_node,
        )
    if tc.midpoint_interpolation in ("velocity", "both"):
        # Native u lives on horizontal links and v on vertical links. Keep
        # the original mapping where the three-node stencil crosses a front.
        wet = np.zeros(tc.grid.number_of_nodes, dtype=bool)
        wet[tc.wet_nodes] = True
        for values, derivative, out, minus, plus, left, right, spacing in (
            (u, dudx, u_node, tc.node_west, tc.node_east,
             tc.west_link_at_node, tc.east_link_at_node, tc.grid.dx),
            (v, dvdy, v_node, tc.node_south, tc.node_north,
             tc.south_link_at_node, tc.north_link_at_node, tc.grid.dy),
        ):
            if values is not None and derivative is not None and out is not None:
                nodes = tc.wet_nodes
                nodes = nodes[wet[minus[nodes]] & wet[plus[nodes]]]
                out[nodes] = _hermite_midpoint(values, derivative, left[nodes], right[nodes], spacing)
    if (U is not None) and (U_node is not None):
        map_mean_of_links_to_node(
            U,
            wet_pwet_nodes,
            north_link_at_node,
            south_link_at_node,
            east_link_at_node,
            west_link_at_node,
            out=U_node,
        )

    if (Cf_link is not None) and (Cf_node is not None):
        map_mean_of_links_to_node(
            Cf_link,
            wet_pwet_nodes,
            north_link_at_node,
            south_link_at_node,
            east_link_at_node,
            west_link_at_node,
            out=Cf_node,
        )

    # tc.grid.map_mean_of_links_to_node(u, out=u_node)
    # tc.grid.map_mean_of_links_to_node(v, out=v_node)
    # tc.grid.map_mean_of_links_to_node(U, out=U_node)
    if (u_node is not None) and (u is not None):
        u_node[tc.horizontally_partial_wet_nodes] = u[tc.partial_wet_horizontal_links]
    if (v_node is not None) and (v is not None):
        v_node[tc.vertically_partial_wet_nodes] = v[tc.partial_wet_vertical_links]

    # update boundary conditions
    if (
        (u is not None)
        and (v is not None)
        and (u_node is not None)
        and (v_node is not None)
    ):
        tc.update_boundary_conditions(
            u=u,
            v=v,
            u_node=u_node,
            v_node=v_node,
        )


def map_mean_of_links_to_node(
    f,
    core,
    north_link_at_node,
    south_link_at_node,
    east_link_at_node,
    west_link_at_node,
    out=None,
):

    n = f.shape[0]
    if out is None:
        out = np.zeros(n)

    out[core] = (
        f[north_link_at_node]
        + f[south_link_at_node]
        + f[east_link_at_node]
        + f[west_link_at_node]
    ) / 4.0

    return out


def map_nodes_to_links(
    tc,
    h=None,
    dhdx=None,
    dhdy=None,
    Ch_i=None,
    dChdx_i=None,
    dChdy_i=None,
    Ch=None,
    eta=None,
    h_link=None,
    Ch_link_i=None,
    Ch_link=None,
):
    """map parameters at nodes to links"""

    north_node_at_vertical_link = tc.north_node_at_vertical_link[
        tc.wet_pwet_vertical_links
    ]
    south_node_at_vertical_link = tc.south_node_at_vertical_link[
        tc.wet_pwet_vertical_links
    ]
    east_node_at_horizontal_link = tc.east_node_at_horizontal_link[
        tc.wet_pwet_horizontal_links
    ]
    west_node_at_horizontal_link = tc.west_node_at_horizontal_link[
        tc.wet_pwet_horizontal_links
    ]
    dx = tc.grid.dx

    if (h is not None) and (h_link is not None):
        # remove negative values
        adjust_negative_values(
            h,
            tc.wet_pwet_nodes,
            *tc.repair_neighbors,
            out_f=h,
        )
        h[tc.reset_nodes] = tc.h_init
        map_mean_of_link_nodes_to_link(
            h,
            tc.wet_pwet_horizontal_links,
            tc.wet_pwet_vertical_links,
            north_node_at_vertical_link,
            south_node_at_vertical_link,
            east_node_at_horizontal_link,
            west_node_at_horizontal_link,
            out=h_link,
        )

    if (Ch_i is not None) and (Ch_link_i is not None):
        # remove negative values
        for i in range(Ch_i.shape[0]):
            adjust_negative_values(
                Ch_i[i, :],
                tc.wet_pwet_nodes,
                *tc.repair_neighbors,
                out_f=Ch_i[i, :],
            )
            Ch_i[:, tc.reset_nodes] = tc.h_init * tc.C_init
            map_mean_of_link_nodes_to_link(
                Ch_i[i, :],
                tc.wet_pwet_horizontal_links,
                tc.wet_pwet_vertical_links,
                north_node_at_vertical_link,
                south_node_at_vertical_link,
                east_node_at_horizontal_link,
                west_node_at_horizontal_link,
                out=Ch_link_i[i, :],
            )

    if dhdx is not None:
        dhdx[tc.reset_nodes] = 0
    if dhdy is not None:
        dhdy[tc.reset_nodes] = 0
    if Ch_i is not None:
        Ch_i[:, tc.reset_nodes] = 0
    if dChdx_i is not None:
        dChdx_i[:, tc.reset_nodes] = 0
    if dChdy_i is not None:
        dChdy_i[:, tc.reset_nodes] = 0
    if Ch is not None:
        Ch[tc.reset_nodes] = 0

    if tc.midpoint_interpolation in ("scalars", "both"):
        for wet_links, gh, gq, spacing in (
            (tc.wet_horizontal_links, dhdx, dChdx_i, tc.grid.dx),
            (tc.wet_vertical_links, dhdy, dChdy_i, tc.grid.dy),
        ):
            ends = tc.grid.nodes_at_link[wet_links]
            interior = (tc.grid.status_at_node[ends] == tc.grid.BC_NODE_IS_CORE).all(axis=1)
            ids = wet_links[interior]
            left, right = ends[interior].T
            if h is not None and h_link is not None and gh is not None:
                h_link[ids] = _hermite_midpoint(h, gh, left, right, spacing)
            if Ch_i is not None and Ch_link_i is not None and gq is not None:
                for q, slope, out in zip(Ch_i, gq, Ch_link_i):
                    value = _hermite_midpoint(q, slope, left, right, spacing)
                    if h is not None and h_link is not None:
                        # Bound the implied concentration as well as h and hC.
                        # Only fully wet endpoints enter this reconstruction.
                        positive = (h[left] > 0) & (h[right] > 0)
                        l, r = left[positive], right[positive]
                        cl, cr = q[l] / h[l], q[r] / h[r]
                        value[positive] = np.clip(
                            value[positive], h_link[ids[positive]] * np.minimum(cl, cr),
                            h_link[ids[positive]] * np.maximum(cl, cr),
                        )
                    out[ids] = value

    # update boundary conditions
    if (
        (h is not None)
        and (Ch_i is not None)
        and (h_link is not None)
        and (Ch_link_i is not None)
        and (eta is not None)
    ):
        tc.update_boundary_conditions(
            h=h, Ch_i=Ch_i, h_link=h_link, Ch_link_i=Ch_link_i, eta=eta
        )

    # total volume of suspended sediment at links (after boundary conditions
    # are applied to Ch_link_i). Write in place so that the caller's array
    # is updated.
    if (Ch_link is not None) and (Ch_link_i is not None):
        Ch_link[:] = np.sum(Ch_link_i, axis=0)


def map_mean_of_link_nodes_to_link(
    f,
    horizontal_link,
    vertical_link,
    north_node_at_vertical_link,
    south_node_at_vertical_link,
    east_node_at_horizontal_link,
    west_node_at_horizontal_link,
    out=None,
    number_of_links=None,
):
    """map mean of parameters at nodes to link

    f holds values at nodes, so the size of the output (the number of
    links) cannot be determined from it. Give either out or
    number_of_links.
    """
    if out is None:
        if number_of_links is None:
            raise ValueError("Either out or number_of_links must be given")
        out = np.zeros(number_of_links, dtype=float)

    out[horizontal_link] = (
        f[east_node_at_horizontal_link] + f[west_node_at_horizontal_link]
    ) / 2.0
    out[vertical_link] = (
        f[north_node_at_vertical_link] + f[south_node_at_vertical_link]
    ) / 2.0

    return out


def find_horizontal_up_down_nodes(tc, u, out_up=None, out_down=None):
    """Find indeces of nodes that locate
    at horizontally upcurrent and downcurrent directions
    """
    if out_up is None:
        out_up = np.empty(u.shape[0], dtype=np.int64)
    if out_down is None:
        out_down = np.empty(u.shape[0], dtype=np.int64)

    out_up[:] = tc.node_west[:]
    out_down[:] = tc.node_east[:]
    negative_u_index = np.where(u < 0)[0]
    out_up[negative_u_index] = tc.node_east[negative_u_index]
    out_down[negative_u_index] = tc.node_west[negative_u_index]

    return out_up, out_down


def find_vertical_up_down_nodes(tc, u, out_up=None, out_down=None):
    """Find indices of nodes that locate
    at vertically upcurrent and downcurrent directions
    """

    if out_up is None:
        out_up = np.empty(u.shape[0], dtype=np.int64)
    if out_down is None:
        out_down = np.empty(u.shape[0], dtype=np.int64)

    out_up[:] = tc.node_south[:]
    out_down[:] = tc.node_north[:]
    negative_u_index = np.where(u < 0)[0]
    out_up[negative_u_index] = tc.node_north[negative_u_index]
    out_down[negative_u_index] = tc.node_south[negative_u_index]

    return out_up, out_down


def find_horizontal_up_down_links(tc, u, out_up=None, out_down=None):
    """Find indices of nodes that locate
    at horizontally upcurrent and downcurrent directions
    """
    if out_up is None:
        out_up = np.zeros(u.shape[0], dtype=np.int64)
    if out_down is None:
        out_down = np.zeros(u.shape[0], dtype=np.int64)

    out_up[:] = tc.link_west[:]
    out_down[:] = tc.link_east[:]
    negative_u_index = np.where(u < 0)[0]
    out_up[negative_u_index] = tc.link_east[negative_u_index]
    out_down[negative_u_index] = tc.link_west[negative_u_index]

    return out_up, out_down


def find_vertical_up_down_links(tc, u, out_up=None, out_down=None):
    """Find indeces of nodes that locate
    at vertically upcurrent and downcurrent directions
    """

    if out_up is None:
        out_up = np.zeros(u.shape[0], dtype=np.int64)
    if out_down is None:
        out_down = np.zeros(u.shape[0], dtype=np.int64)

    out_up[:] = tc.link_south[:]
    out_down[:] = tc.link_north[:]
    negative_u_index = np.where(u < 0)[0]
    out_up[negative_u_index] = tc.link_north[negative_u_index]
    out_down[negative_u_index] = tc.link_south[negative_u_index]

    return out_up, out_down


def find_boundary_links_nodes(tc):
    """find and record boundary links and nodes"""
    grid = tc.grid

    # Boundary Types
    FIXED_GRADIENT = grid.BC_NODE_IS_FIXED_GRADIENT
    FIXED_VALUE = grid.BC_NODE_IS_FIXED_VALUE
    CLOSED = grid.BC_NODE_IS_CLOSED

    # Find boundary and edge links
    bound_link_north = tc.south_link_at_node[grid.nodes_at_top_edge]
    bound_link_south = tc.north_link_at_node[grid.nodes_at_bottom_edge]
    bound_link_east = tc.west_link_at_node[grid.nodes_at_right_edge]
    bound_link_west = tc.east_link_at_node[grid.nodes_at_left_edge]
    edge_link_north = links.top_edge_horizontal_ids(grid.shape)
    edge_link_south = links.bottom_edge_horizontal_ids(grid.shape)
    edge_link_east = links.right_edge_vertical_ids(grid.shape)
    edge_link_west = links.left_edge_vertical_ids(grid.shape)
    tc.bound_links = np.unique(
        np.concatenate(
            [bound_link_north, bound_link_south, bound_link_east, bound_link_west]
        )
    )
    tc.edge_links = np.unique(
        np.concatenate(
            [edge_link_north, edge_link_south, edge_link_east, edge_link_west]
        )
    )

    ##################################
    # fixed gradient nodes and links #
    ##################################
    tc.fixed_grad_link_at_north = bound_link_north[
        grid.node_is_boundary(
            tc.north_node_at_vertical_link[bound_link_north],
            boundary_flag=FIXED_GRADIENT,
        )
    ]
    tc.fixed_grad_link_at_south = bound_link_south[
        grid.node_is_boundary(
            tc.south_node_at_vertical_link[bound_link_south],
            boundary_flag=FIXED_GRADIENT,
        )
    ]
    tc.fixed_grad_link_at_east = bound_link_east[
        grid.node_is_boundary(
            tc.east_node_at_horizontal_link[bound_link_east],
            boundary_flag=FIXED_GRADIENT,
        )
    ]
    tc.fixed_grad_link_at_west = bound_link_west[
        grid.node_is_boundary(
            tc.west_node_at_horizontal_link[bound_link_west],
            boundary_flag=FIXED_GRADIENT,
        )
    ]
    tc.fixed_grad_edge_link_at_north = edge_link_north[
        grid.node_is_boundary(
            tc.east_node_at_horizontal_link[edge_link_north],
            boundary_flag=FIXED_GRADIENT,
        )
    ]
    tc.fixed_grad_edge_link_at_south = edge_link_south[
        grid.node_is_boundary(
            tc.east_node_at_horizontal_link[edge_link_south],
            boundary_flag=FIXED_GRADIENT,
        )
    ]
    tc.fixed_grad_edge_link_at_east = edge_link_east[
        grid.node_is_boundary(
            tc.north_node_at_vertical_link[edge_link_east], boundary_flag=FIXED_GRADIENT
        )
    ]
    tc.fixed_grad_edge_link_at_west = edge_link_west[
        grid.node_is_boundary(
            tc.north_node_at_vertical_link[edge_link_west], boundary_flag=FIXED_GRADIENT
        )
    ]
    tc.fixed_grad_anchor_link_at_north = tc.link_south[tc.fixed_grad_link_at_north]
    tc.fixed_grad_anchor_link_at_south = tc.link_north[tc.fixed_grad_link_at_south]
    tc.fixed_grad_anchor_link_at_east = tc.link_west[tc.fixed_grad_link_at_east]
    tc.fixed_grad_anchor_link_at_west = tc.link_east[tc.fixed_grad_link_at_west]
    tc.fixed_grad_anchor_edge_link_at_north = tc.link_south[
        tc.fixed_grad_edge_link_at_north
    ]
    tc.fixed_grad_anchor_edge_link_at_south = tc.link_north[
        tc.fixed_grad_edge_link_at_south
    ]
    tc.fixed_grad_anchor_edge_link_at_east = tc.link_west[
        tc.fixed_grad_edge_link_at_east
    ]
    tc.fixed_grad_anchor_edge_link_at_west = tc.link_east[
        tc.fixed_grad_edge_link_at_west
    ]

    # Fixed gradient nodes and adjacent nodes (anchor)
    tc.fixed_grad_nodes = grid.fixed_gradient_boundary_nodes
    tc.fixed_grad_anchor_nodes = grid.fixed_gradient_boundary_node_anchor_node

    # Fixed gradient links and adjacent links (anchor)
    tc.fixed_grad_links = np.concatenate(
        [
            tc.fixed_grad_link_at_north,
            tc.fixed_grad_link_at_south,
            tc.fixed_grad_link_at_east,
            tc.fixed_grad_link_at_west,
            tc.fixed_grad_edge_link_at_north,
            tc.fixed_grad_edge_link_at_south,
            tc.fixed_grad_edge_link_at_east,
            tc.fixed_grad_edge_link_at_west,
        ]
    )
    tc.fixed_grad_anchor_links = np.concatenate(
        [
            tc.fixed_grad_anchor_link_at_north,
            tc.fixed_grad_anchor_link_at_south,
            tc.fixed_grad_anchor_link_at_east,
            tc.fixed_grad_anchor_link_at_west,
            tc.fixed_grad_anchor_edge_link_at_north,
            tc.fixed_grad_anchor_edge_link_at_south,
            tc.fixed_grad_anchor_edge_link_at_east,
            tc.fixed_grad_anchor_edge_link_at_west,
        ]
    )

    ###############################
    # fixed value nodes and links #
    ###############################
    fixed_value_nodes_at_north = tc.grid.nodes_at_top_edge[
        grid.node_is_boundary(tc.grid.nodes_at_top_edge, boundary_flag=FIXED_VALUE)
    ]
    fixed_value_nodes_at_south = tc.grid.nodes_at_bottom_edge[
        grid.node_is_boundary(tc.grid.nodes_at_bottom_edge, boundary_flag=FIXED_VALUE)
    ]
    fixed_value_nodes_at_east = tc.grid.nodes_at_right_edge[
        grid.node_is_boundary(tc.grid.nodes_at_right_edge, boundary_flag=FIXED_VALUE)
    ]
    fixed_value_nodes_at_west = tc.grid.nodes_at_left_edge[
        grid.node_is_boundary(tc.grid.nodes_at_left_edge, boundary_flag=FIXED_VALUE)
    ]
    fixed_value_anchor_nodes_at_north = tc.node_south[fixed_value_nodes_at_north]
    fixed_value_anchor_nodes_at_south = tc.node_north[fixed_value_nodes_at_south]
    fixed_value_anchor_nodes_at_east = tc.node_west[fixed_value_nodes_at_east]
    fixed_value_anchor_nodes_at_west = tc.node_east[fixed_value_nodes_at_west]
    fixed_value_link_at_north = bound_link_north[
        grid.node_is_boundary(
            tc.north_node_at_vertical_link[bound_link_north], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_link_at_south = bound_link_south[
        grid.node_is_boundary(
            tc.south_node_at_vertical_link[bound_link_south], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_link_at_east = bound_link_east[
        grid.node_is_boundary(
            tc.east_node_at_horizontal_link[bound_link_east], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_link_at_west = bound_link_west[
        grid.node_is_boundary(
            tc.west_node_at_horizontal_link[bound_link_west], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_anchor_link_at_north = tc.link_south[fixed_value_link_at_north]
    fixed_value_anchor_link_at_south = tc.link_north[fixed_value_link_at_south]
    fixed_value_anchor_link_at_east = tc.link_west[fixed_value_link_at_east]
    fixed_value_anchor_link_at_west = tc.link_east[fixed_value_link_at_west]
    fixed_value_edge_link_at_north = edge_link_north[
        grid.node_is_boundary(
            tc.east_node_at_horizontal_link[edge_link_north], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_edge_link_at_south = edge_link_south[
        grid.node_is_boundary(
            tc.east_node_at_horizontal_link[edge_link_south], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_edge_link_at_east = edge_link_east[
        grid.node_is_boundary(
            tc.north_node_at_vertical_link[edge_link_east], boundary_flag=FIXED_VALUE
        )
    ]
    fixed_value_edge_link_at_west = edge_link_west[
        grid.node_is_boundary(
            tc.north_node_at_vertical_link[edge_link_west], boundary_flag=FIXED_VALUE
        )
    ]

    # To avoid referreing indeces that do not exist
    tc.link_north[fixed_value_link_at_north] = fixed_value_link_at_north
    tc.link_south[fixed_value_link_at_south] = fixed_value_link_at_south
    tc.link_east[fixed_value_link_at_east] = fixed_value_link_at_east
    tc.link_west[fixed_value_link_at_west] = fixed_value_link_at_west

    # Record fixed value nodes and links with anchor and edge links
    tc.fixed_value_nodes = np.concatenate(
        [
            fixed_value_nodes_at_north,
            fixed_value_nodes_at_south,
            fixed_value_nodes_at_east,
            fixed_value_nodes_at_west,
        ]
    )
    tc.fixed_value_anchor_nodes = np.concatenate(
        [
            fixed_value_anchor_nodes_at_north,
            fixed_value_anchor_nodes_at_south,
            fixed_value_anchor_nodes_at_east,
            fixed_value_anchor_nodes_at_west,
        ]
    )
    tc.fixed_value_links = np.concatenate(
        [
            fixed_value_link_at_north,
            fixed_value_link_at_south,
            fixed_value_link_at_east,
            fixed_value_link_at_west,
        ]
    )
    tc.fixed_value_anchor_links = np.concatenate(
        [
            fixed_value_anchor_link_at_north,
            fixed_value_anchor_link_at_south,
            fixed_value_anchor_link_at_east,
            fixed_value_anchor_link_at_west,
        ]
    )
    tc.fixed_value_edge_links = np.concatenate(
        [
            fixed_value_edge_link_at_north,
            fixed_value_edge_link_at_south,
            fixed_value_edge_link_at_east,
            fixed_value_edge_link_at_west,
        ]
    )


def adjust_negative_values(
    f,
    core,
    east_id,
    west_id,
    north_id,
    south_id,
    out_f=None,
    loop=10,
):

    if out_f is None:
        out_f = f.copy()

    # A tiny signed interpolation residual must not trigger a redistribution
    # proportional to an entire neighbouring column. Scale the tolerance per
    # field, so proportional h and h*C_i get identical relative treatment.
    out_f[:] = f
    to_fix = core[out_f[core] < 0.]
    if not to_fix.size:
        return out_f
    tol = 64. * np.finfo(out_f.dtype).eps * np.max(np.abs(out_f[core]))
    # Correct only the deficit. In each round, each depleted node draws
    # from its positive active face neighbours in proportion to availability.
    # Simultaneous requests sharing a donor are capped by its inventory.
    # The stencil maps an impermeable face to self (never a positive donor).
    out_f[to_fix[out_f[to_fix] >= -tol]] = 0.
    to_fix = to_fix[out_f[to_fix] < 0.]
    if not to_fix.size:
        return out_f
    active = np.zeros(len(out_f), dtype=bool)
    active[core] = True
    for _ in range(loop):
        adj = np.column_stack([nb[to_fix] for nb in (east_id, west_id, north_id, south_id)])
        allowed = (adj >= 0) & active[adj] & (out_f[adj] > 0.)
        reserve = np.where(allowed, out_f[adj], 0.)
        total = reserve.sum(axis=1)
        if not np.any(total > 0.):
            break
        factor = np.divide(-out_f[to_fix], total, out=np.zeros_like(total), where=total>0.)
        requests = reserve * factor[:, None]
        donor = adj[allowed]
        demand = np.bincount(donor, weights=requests[allowed], minlength=len(out_f))
        ids = np.flatnonzero(demand > 0.)
        fraction = np.ones_like(out_f)
        fraction[ids] = np.minimum(1., out_f[ids] / demand[ids])
        requests[allowed] *= fraction[donor]
        out_f[ids] -= np.minimum(out_f[ids], demand[ids])
        out_f[to_fix] = np.minimum(0., out_f[to_fix] + requests.sum(axis=1))
        to_fix = to_fix[out_f[to_fix] < -tol]
        if not to_fix.size:
            break
    # Isolated deficits with insufficient local inventory cannot be repaired
    # conservatively here. Keep the positivity floor local to the active set.
    out_f[core[out_f[core] < 0.]] = 0.
    return out_f


def _guess_at_location(grid, names):
    """Guess the location ('node' or 'cell') where the fields `names` are
    defined. Return None if `names` is None or if the location cannot be
    determined.
    """
    if names is None:
        return None
    for at in ("node", "cell"):
        if all(name in grid[at] for name in names):
            return at
    return None


def write_netcdf(
    path,
    grid,
    attrs=None,
    append=False,
    format="NETCDF3_64BIT",
    names=None,
    at=None,
    time=None,
    raster=False,
):
    """Write landlab fields to netcdf.

    Write the data and grid information for *grid* to *path* as NetCDF.
    If the *append* keyword argument in True, append the data to an existing
    file, if it exists. Otherwise, clobber an existing files.

    Parameters
    ----------
    path : str
        Path to output file.
    grid : RasterModelGrid
        Landlab RasterModelGrid object that holds a grid and associated values.
    append : boolean, optional
        Append data to an existing file, otherwise clobber the file.
    format : {'NETCDF3_CLASSIC', 'NETCDF3_64BIT', 'NETCDF4_CLASSIC', 'NETCDF4'}
        Format of output netcdf file.
    attrs : dict
        Attributes to add to netcdf file.
    names : iterable of str, optional
        Names of the fields to include in the netcdf file. If not provided,
        write all fields.
    at : {'node', 'cell'}, optional
        The location where values are defined.
    raster : bool, optional
        Indicate whether spatial dimensions are written as full value arrays
        (default) or just as coordinate dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> from landlab import RasterModelGrid
    >>> from landlab.io.netcdf import write_netcdf

    Create a uniform rectilinear grid with four rows and 3 columns, and add
    some data fields to it.

    >>> rmg = RasterModelGrid((4, 3))
    >>> rmg.at_node["topographic__elevation"] = np.arange(12.0)
    >>> rmg.at_node["uplift_rate"] = 2.0 * np.arange(12.0)

    Create a temporary directory to write the netcdf file into.

    >>> import tempfile, os
    >>> temp_dir = tempfile.mkdtemp()
    >>> os.chdir(temp_dir)

    Write the grid to a netcdf3 file but only include the *uplift_rate*
    data in the file.

    >>> write_netcdf("test.nc", rmg, format="NETCDF3_64BIT", names="uplift_rate")

    Read the file back in and check its contents.

    >>> from scipy.io import netcdf
    >>> fp = netcdf.netcdf_file("test.nc", "r")
    >>> "uplift_rate" in fp.variables
    True
    >>> "topographic__elevation" in fp.variables
    False
    >>> fp.variables["uplift_rate"][:].flatten().astype("=f8")
    array([  0.,   2.,   4.,   6.,   8.,  10.,  12.,  14.,  16.,  18.,  20.,
            22.])

    >>> rmg.at_cell["air__temperature"] = np.arange(2.0)
    >>> write_netcdf(
    ...     "test-cell.nc",
    ...     rmg,
    ...     format="NETCDF3_64BIT",
    ...     names="air__temperature",
    ...     at="cell",
    ... )
    """
    path = pathlib.Path(path)
    if append and not path.exists():
        append = False

    if at not in (None, "cell", "node"):
        raise ValueError("value location not understood")

    if isinstance(names, str):
        names = (names,)

    at = at or _guess_at_location(grid, names) or "node"
    if names is None:
        names = grid[at].keys()

    if not set(grid[at].keys()).issuperset(names):
        raise ValueError("values must be on either cells or nodes, not both")

    attrs = attrs or {}

    if append:
        dims = ("nt", "nj", "ni")
    else:
        dims = ("nj", "ni")

    shape = grid.shape

    if at == "cell":
        shape = shape[0] - 2, shape[1] - 2

    data = {}
    if append:
        with xr.open_dataset(path) as dataset:
            time_varying_names = [
                name for name in dataset.variables if "nt" in dataset[name].dims
            ]
            for name in set(time_varying_names) & set(names):
                values = getattr(grid, "at_" + at)[name].reshape((1,) + shape)
                data[name] = (dims, np.concatenate([dataset[name].values, values]))

            if "nt" not in dataset.variables:
                times = np.arange(len(dataset["nt"]) + 1)
            else:
                times = np.concatenate((dataset["nt"].values, [0.0]))

        if time is None:
            times[-1] = times[-2] + 1.0
        else:
            times[-1] = time
        data["nt"] = (("nt",), times)

    if at == "cell":
        data["x_bnds"] = (
            ("nj", "ni", "nv"),
            grid.x_of_corner[grid.corners_at_cell].reshape(shape + (4,)),
        )
        data["y_bnds"] = (
            ("nj", "ni", "nv"),
            grid.y_of_corner[grid.corners_at_cell].reshape(shape + (4,)),
        )
    else:
        if raster:
            data["ni"] = (("ni"), grid.x_of_node.reshape(shape)[0, :])
            data["nj"] = (("nj"), grid.y_of_node.reshape(shape)[:, 0])
        else:
            data["ni"] = (("nj", "ni"), grid.x_of_node.reshape(shape))
            data["nj"] = (("nj", "ni"), grid.y_of_node.reshape(shape))

    if not append:
        if time is not None:
            data["t"] = [time]
        for name in names:
            data[name] = (
                dims,
                # getattr(grid, "at_" + at)[name].reshape((-1,) + shape),
                getattr(grid, "at_" + at)[name].reshape(shape),
            )

    dataset = xr.Dataset(data, attrs=attrs)

    if append:
        dataset.to_netcdf(path, mode="w", format=format, unlimited_dims=("nt",))
    else:
        dataset.to_netcdf(path, mode="w", format=format)
