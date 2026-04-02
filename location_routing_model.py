# -*- coding: utf-8 -*-
"""
Created on Wed Dec 24 03:11:33 2025

@author: lalka
"""

# -*- coding: utf-8 -*-


import itertools
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB


# ----------------------------
# CONFIG
# ----------------------------
EXCEL_PATH = Path(r"C:\Users\Defne Karaman\OneDrive\Masaüstü\Perishable-Emergency-Distribution-Data(1).xlsx")

MAIN_SPEED_KMPH = 100.0
EXPRESS_SPEED_KMPH = 1.1 * MAIN_SPEED_KMPH
N_HUBS_TO_OPEN = 4
MAX_ROUTE_HOURS = 12.0

# Candidate hubs (we match to Excel labels)
CANDIDATE_CITIES_RAW = [
    "Adana", "Ankara", "Antalya", "Bursa", "Edirne", "Eskisehir",
    "Mersin", "Istanbul", "Izmir", "Kocaeli", "Konya", "Mugla"
]

# Helps match “Mersin” if Excel uses “İÇEL”
MANUAL_NORMALIZED_OVERRIDES = {"mersin": "icel"}

# How many Q1-optimal solutions to request from Gurobi’s solution pool
POOL_SOLUTIONS = 100  

# Tolerance for considering Z equal (floating point)
Z_TOL = 1e-6


def normalize_name(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = "".join(ch for ch in s if ch.isalnum())
    return s


def match_hub_candidates(cities, raw_candidates):
    norm_to_original = {normalize_name(c): c for c in cities}
    matched = []
    for cand in raw_candidates:
        key = normalize_name(cand)
        if key in MANUAL_NORMALIZED_OVERRIDES:
            key2 = MANUAL_NORMALIZED_OVERRIDES[key]
            if key2 in norm_to_original:
                matched.append(norm_to_original[key2])
                continue
        if key in norm_to_original:
            matched.append(norm_to_original[key])
    return list(dict.fromkeys(matched))  # unique, keep order



# distance matrix

def ensure_xlsx(xls_path: Path) -> Path:
    xls_path = xls_path.resolve()
    xlsx_path = xls_path.with_suffix(".xlsx")
    if xlsx_path.exists():
        return xlsx_path

    try:
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(xls_path.parent), str(xls_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to convert {xls_path.name} to .xlsx using soffice. "
            f"Install LibreOffice/soffice or manually save as .xlsx. Error: {e}"
        )

    if not xlsx_path.exists():
        raise RuntimeError("Conversion ran but .xlsx file not found.")
    return xlsx_path


def load_distance_matrix(xls_or_xlsx_path: str):
    path = Path(xls_or_xlsx_path)
    if path.suffix.lower() == ".xls":
        path = ensure_xlsx(path)

    df = pd.read_excel(path, sheet_name=0)

    cities = list(df.columns[1:])
    df.index = df.iloc[:, 0]
    df = df.drop(columns=df.columns[0])

    # Force same ordering for rows/cols
    df = df.loc[cities, cities]

    D = df.to_numpy(dtype=float)
    D = np.where(np.isnan(D), 0.0, D)
    idx = {c: i for i, c in enumerate(cities)}
    return cities, D, idx



# Q1: Build MILP model (objective unchanged) + solution pool

def build_q1_model(cities, D, idx, hub_candidates_dataset,
                   p=N_HUBS_TO_OPEN,
                   vm=MAIN_SPEED_KMPH,
                   ve=EXPRESS_SPEED_KMPH,
                   verbose=True,
                   pool_solutions=POOL_SOLUTIONS):
    """
    Returns (model, y_vars, x_vars, Z_var, H_indices)
    """
    I = list(range(len(cities)))
    H_names = list(hub_candidates_dataset)
    H = [idx[name] for name in H_names]

    # Main travel times (directed)
    tm = {(i, h): float(D[i, h]) / vm for i in I for h in H}

    # Express times (undirected pairs)
    pairs = list(itertools.combinations(H, 2))
    te = {}
    for h1, h2 in pairs:
        dist_und = max(float(D[h1, h2]), float(D[h2, h1]))
        te[h1, h2] = dist_und / ve

    m = gp.Model("Q1_MILP_MinMax")

    # Output
    if not verbose:
        m.Params.OutputFlag = 0

    #Solution pool parameters
    m.Params.PoolSearchMode = 2      
    m.Params.PoolSolutions = int(pool_solutions)
    m.Params.PoolGap = 0.0            # keep only optimal 
    try:
        m.Params.PoolGapAbs = Z_TOL
    except Exception:
        pass

    # Variables
    y = m.addVars(H, vtype=GRB.BINARY, name="y")         # open hubs
    x = m.addVars(I, H, vtype=GRB.BINARY, name="x")      # assignment
    u = m.addVars(pairs, vtype=GRB.BINARY, name="u")     # u[h1,h2] = y[h1]*y[h2]
    Z = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="Z")

    # Objective
    m.setObjective(Z, GRB.MINIMIZE)

    # p hubs
    m.addConstr(gp.quicksum(y[h] for h in H) == p, name="open_p")

    # Each LED assigned to one hub; only to open hubs
    for i in I:
        m.addConstr(gp.quicksum(x[i, h] for h in H) == 1, name=f"assign_{i}")
        for h in H:
            m.addConstr(x[i, h] <= y[h], name=f"link_{i}_{h}")

        # Main-line max constraint
        m.addConstr(gp.quicksum(tm[i, h] * x[i, h] for h in H) <= Z, name=f"main_max_{i}")

    # Express constraints
    for (h1, h2) in pairs:
        m.addConstr(u[h1, h2] <= y[h1], name=f"u_le_y1_{h1}_{h2}")
        m.addConstr(u[h1, h2] <= y[h2], name=f"u_le_y2_{h1}_{h2}")
        m.addConstr(u[h1, h2] >= y[h1] + y[h2] - 1, name=f"u_ge_{h1}_{h2}")
        m.addConstr(te[h1, h2] * u[h1, h2] <= Z, name=f"expr_max_{h1}_{h2}")

    return m, y, x, Z, H, H_names


def extract_hub_set_from_pool_solution(m, y_vars, H, cities, solnum):
    """
    Extract opened hubs (names) from solution pool entry solnum.
    """
    m.Params.SolutionNumber = solnum
    opened = [h for h in H if y_vars[h].Xn > 0.5]
    opened_names = [cities[h] for h in opened]
    opened_names.sort()
    return opened_names


# Assignment for routing: nearest open hub
def nearest_assignment(cities, D, idx, opened_hubs):
    assignment = {}
    for city in cities:
        i = idx[city]
        best_h = min(opened_hubs, key=lambda h: D[i, idx[h]])
        assignment[city] = best_h
    return assignment


def q1_components(cities, D, idx, opened_hubs, assignment):
    main_max = 0.0
    for city in cities:
        main_max = max(main_max, float(D[idx[city], idx[assignment[city]]]) / MAIN_SPEED_KMPH)

    express_max = 0.0
    hub_idx = [idx[h] for h in opened_hubs]
    for a, b in itertools.combinations(hub_idx, 2):
        dist_und = max(float(D[a, b]), float(D[b, a]))
        express_max = max(express_max, dist_und / EXPRESS_SPEED_KMPH)

    Z = max(main_max, express_max)
    return Z, main_max, express_max



# Q2: Savings-only routing 
def route_distance_km(route, D):
    return sum(D[route[i], route[i + 1]] for i in range(len(route) - 1))


def route_time_hours(route, D):
    return route_distance_km(route, D) / MAIN_SPEED_KMPH


def clarke_wright(depot, customers, D, max_time=MAX_ROUTE_HOURS):
    routes = {c: [depot, c, depot] for c in customers}
    node_to_routekey = {c: c for c in customers}

    savings = []
    for i, j in itertools.combinations(customers, 2):
        s = D[depot, i] + D[depot, j] - D[i, j]
        savings.append((s, i, j))
    savings.sort(reverse=True, key=lambda x: x[0])

    for _, i, j in savings:
        ri = node_to_routekey.get(i)
        rj = node_to_routekey.get(j)
        if ri is None or rj is None or ri == rj:
            continue

        route_i = routes[ri]
        route_j = routes[rj]
        merged = None

        if route_i[-2] == i and route_j[1] == j:
            merged = route_i[:-1] + route_j[1:]
        elif route_i[1] == i and route_j[-2] == j:
            merged = route_j[:-1] + route_i[1:]
        elif route_i[-2] == i and route_j[-2] == j:
            merged = route_i[:-1] + list(reversed(route_j[1:-1])) + [depot]
        elif route_i[1] == i and route_j[1] == j:
            merged = [depot] + list(reversed(route_i[1:-1])) + route_j[1:]

        if merged is None:
            continue

        if route_time_hours(merged, D) <= max_time + 1e-9:
            routes[ri] = merged
            del routes[rj]
            for node in merged[1:-1]:
                node_to_routekey[node] = ri

    return list(routes.values())


def solve_q2(opened_hubs, assignment, cities, D, idx):
    routes_by_hub = {}
    total_trucks = 0
    total_hours = 0.0

    for hub in opened_hubs:
        depot = idx[hub]
        assigned_cities = [c for c in cities if assignment[c] == hub and c != hub]
        customers = [idx[c] for c in assigned_cities]

        if not customers:
            routes_by_hub[hub] = []
            continue

        routes = clarke_wright(depot, customers, D, max_time=MAX_ROUTE_HOURS)
        routes_by_hub[hub] = routes

        total_trucks += len(routes)
        total_hours += sum(route_time_hours(r, D) for r in routes)

    return routes_by_hub, total_trucks, total_hours


# Q3: Analyses based on X* trucks from Part 2
def flatten_routes(routes_by_hub):
    """
    Returns a list of dicts:
      [{"hub": hub_name, "route": [node_idx...]}]
    """
    all_routes = []
    for hub, routes in routes_by_hub.items():
        for r in routes:
            all_routes.append({"hub": hub, "route": r})
    return all_routes


def total_distance_km_routes(routes_by_hub, D):
    tot = 0.0
    for hub, routes in routes_by_hub.items():
        for r in routes:
            tot += route_distance_km(r, D)
    return tot


def total_hours_routes(routes_by_hub, D):
    tot = 0.0
    for hub, routes in routes_by_hub.items():
        for r in routes:
            tot += route_time_hours(r, D)
    return tot


def schedule_routes_makespan_milp(route_hours, X, verbose=False):
    """
    Case A (X < X*): Assign fixed routes to X trucks, minimize maximum workload M.
    MILP:
      min M
      s.t. sum_t a[r,t] = 1                  for each route r
           sum_r h[r]*a[r,t] <= M            for each truck t
           a[r,t] in {0,1}, M >= 0
    Returns: (M*, loads_per_truck, assignment list of lists of route indices)
    """
    R = list(range(len(route_hours)))
    T = list(range(X))

    m = gp.Model("Q3_route_scheduling")
    if not verbose:
        m.Params.OutputFlag = 0

    a = m.addVars(R, T, vtype=GRB.BINARY, name="a")
    M = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="M")

    # each route assigned once
    for r in R:
        m.addConstr(gp.quicksum(a[r, t] for t in T) == 1, name=f"assign_{r}")

    # truck workload <= M
    for t in T:
        m.addConstr(gp.quicksum(route_hours[r] * a[r, t] for r in R) <= M, name=f"load_{t}")

    m.setObjective(M, GRB.MINIMIZE)
    m.optimize()

    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Scheduling MILP not optimal. Status={m.Status}")

    loads = [0.0] * X
    routes_on_truck = [[] for _ in range(X)]
    for r in R:
        for t in T:
            if a[r, t].X > 0.5:
                routes_on_truck[t].append(r)
                loads[t] += route_hours[r]
                break

    return float(M.X), loads, routes_on_truck


def best_split_of_route(route, depot, D, max_time=MAX_ROUTE_HOURS):
    """
    Find best feasible split of a single route into 2 routes:
      route = [depot, v1, v2, ..., vk, depot]
    Split point after position s in the internal sequence -> two routes:
      r1 = [depot, v1..vs, depot]
      r2 = [depot, v(s+1)..vk, depot]
    Choose split that MINIMIZES increase in total distance, keeping both routes <= max_time.
    Returns None if no feasible split.
    """
    if len(route) <= 3:
        return None  # only one customer -> can't split

    inner = route[1:-1]
    best = None

    base_dist = route_distance_km(route, D)

    for s in range(1, len(inner)):  
        r1 = [depot] + inner[:s] + [depot]
        r2 = [depot] + inner[s:] + [depot]

        if route_time_hours(r1, D) <= max_time + 1e-9 and route_time_hours(r2, D) <= max_time + 1e-9:
            new_dist = route_distance_km(r1, D) + route_distance_km(r2, D)
            delta = new_dist - base_dist
            if best is None or delta < best["delta"]:
                best = {"r1": r1, "r2": r2, "delta": delta}

    return best


def improve_with_more_trucks_by_splitting(routes_by_hub, cities, D, idx, X_prime, max_time=MAX_ROUTE_HOURS):
    """
    Case B (X' > X*): Create more routes (more trucks) by splitting existing routes
    with minimum distance increase each time, subject to per-route max_time.
    Returns: (new_routes_by_hub, total_distance_km)
    """
    new_routes = {hub: [r[:] for r in routes] for hub, routes in routes_by_hub.items()}

    def current_X(routes_dict):
        return sum(len(v) for v in routes_dict.values())

    while current_X(new_routes) < X_prime:
        best_move = None

        # Search all possible single splits, pick least distance increase
        for hub, routes in new_routes.items():
            depot = idx[hub]
            for ri, r in enumerate(routes):
                cand = best_split_of_route(r, depot, D, max_time=max_time)
                if cand is None:
                    continue
                if best_move is None or cand["delta"] < best_move["delta"]:
                    best_move = {
                        "hub": hub,
                        "ri": ri,
                        "r1": cand["r1"],
                        "r2": cand["r2"],
                        "delta": cand["delta"],
                    }

        if best_move is None:
            # no feasible splits remain
            break

        hub = best_move["hub"]
        ri = best_move["ri"]
        old = new_routes[hub][ri]
        new_routes[hub][ri] = best_move["r1"]
        new_routes[hub].append(best_move["r2"])

    return new_routes, total_distance_km_routes(new_routes, D)


def q3_analysis(routes_by_hub, cities, D, idx,
                X_less_list=None,
                X_more_list=None,
                verbose_sched=False):
    """
    Prints a three-step style analysis for both cases.
    - X_less_list: list of X values (< X*) to analyze (e.g., [X*-1, X*-2])
    - X_more_list: list of X' values (> X*) to analyze (e.g., [X*+1, X*+2])
    """
    all_routes = flatten_routes(routes_by_hub)
    X_star = len(all_routes)
    total_hours = total_hours_routes(routes_by_hub, D)
    total_dist = total_distance_km_routes(routes_by_hub, D)

    route_hours = [route_time_hours(r["route"], D) for r in all_routes]

    print("\n===== Q3 ANALYSIS =====")
    print(f"Baseline from Part 2: X* = {X_star} trucks (routes)")
    print(f"  Total travel time = {total_hours:.2f} hours")
    print(f"  Total travel distance = {total_dist:.2f} km")

    # Case 1: fewer trucks 
    if X_less_list:
        print("\n--- Case A: Agency can afford only X < X* trucks ---")
        for X in X_less_list:
            if X <= 0 or X >= X_star:
                continue

            # Inputs
            print(f"\n[Case A] X = {X}")
            print("Step 1) Keep Part 2 routes fixed; assign these routes to X trucks.")
            
            M_star, loads, assign = schedule_routes_makespan_milp(route_hours, X, verbose=verbose_sched)
            print("Step 2) Solve a makespan-minimization scheduling MILP to minimize max driver working time M.")

            
            overtime = max(0.0, M_star - MAX_ROUTE_HOURS)
            print(f"Step 3) Minimum possible max driver working time M* = {M_star:.2f} hours.")
            if overtime > 1e-9:
                print(f"        => Each driver would need to work up to {overtime:.2f} extra hours beyond 12h.")
            else:
                print("        => Still feasible within 12h (no extra hours needed).")

    # Case 2: more trucks
    if X_more_list:
        print("\n--- Case B: Agency has X' > X* trucks ---")
        for Xp in X_more_list:
            if Xp <= X_star:
                continue

            print(f"\n[Case B] X' = {Xp}")
            print("Step 1) Start from Part 2 routes and allow using more trucks (more routes).")

            new_routes, new_dist = improve_with_more_trucks_by_splitting(
                routes_by_hub, cities, D, idx, X_prime=Xp, max_time=MAX_ROUTE_HOURS
            )

            print("Step 2) Apply route-splitting with minimum distance increase, keeping each route <= 12h.")

            delta = new_dist - total_dist
            print(f"Step 3) New total travel distance (heuristic-minimized for X') = {new_dist:.2f} km.")
            print(f"        Change vs baseline = {delta:+.2f} km (positive means more distance).")

# Q4 (Bonus): Integrated location + routing (route-based MILP)
import random

MAIN_TRUCKS_AVAILABLE = 20
MAIN_SHIFT_HOURS_Q4 = 8.0
EXPRESS_SHIFT_HOURS_Q4 = 12.0

def clarke_wright_randomized(depot, customers, D, max_time, seed=0, noise=1e-3):
    """
    Clarke–Wright with a tiny random perturbation to savings to generate diverse routes.
    """
    rng = random.Random(seed)

    routes = {c: [depot, c, depot] for c in customers}
    node_to_routekey = {c: c for c in customers}

    savings = []
    for i, j in itertools.combinations(customers, 2):
        s = D[depot, i] + D[depot, j] - D[i, j]
        s = s + noise * rng.random()  # perturb
        savings.append((s, i, j))
    savings.sort(reverse=True, key=lambda x: x[0])

    for _, i, j in savings:
        ri = node_to_routekey.get(i)
        rj = node_to_routekey.get(j)
        if ri is None or rj is None or ri == rj:
            continue

        route_i = routes[ri]
        route_j = routes[rj]
        merged = None

        if route_i[-2] == i and route_j[1] == j:
            merged = route_i[:-1] + route_j[1:]
        elif route_i[1] == i and route_j[-2] == j:
            merged = route_j[:-1] + route_i[1:]
        elif route_i[-2] == i and route_j[-2] == j:
            merged = route_i[:-1] + list(reversed(route_j[1:-1])) + [depot]
        elif route_i[1] == i and route_j[1] == j:
            merged = [depot] + list(reversed(route_i[1:-1])) + route_j[1:]

        if merged is None:
            continue

        if route_time_hours(merged, D) <= max_time + 1e-9:
            routes[ri] = merged
            del routes[rj]
            for node in merged[1:-1]:
                node_to_routekey[node] = ri

    return list(routes.values())


def generate_route_pool(cities, D, idx, hub_candidates, max_time=MAIN_SHIFT_HOURS_Q4,
                        n_random_partitions_per_hub=40, seed_base=123):
    """
    Build a pool of feasible routes.
    Each route is tied to one depot hub h and has duration <= max_time.
    We include:
      - all singleton routes [h, i, h] for every hub h and city i != h
      - routes from multiple randomized Clarke–Wright runs per hub (each run yields a partition)
    Returns:
      routes: list of dicts with keys: hub(str), seq(list[int]), time(float), customers(set[int])
    """
    n = len(cities)
    all_city_idx = list(range(n))

    routes = []
    seen = set()  # (hub_name, tuple(seq))

    for hub_name in hub_candidates:
        h = idx[hub_name]
        customers_all = [i for i in all_city_idx if i != h]

        # 1) singleton routes
        for i in customers_all:
            seq = (h, i, h)
            t = route_time_hours(list(seq), D)
            if t <= max_time + 1e-9:
                key = (hub_name, seq)
                if key not in seen:
                    seen.add(key)
                    routes.append({
                        "hub": hub_name,
                        "seq": list(seq),
                        "time": float(t),
                        "customers": {i},
                    })

        # 2) randomized partitions -> add each route from each run
        for r in range(n_random_partitions_per_hub):
            seed = seed_base + 1000 * (hash(hub_name) % 100000) + r
            part_routes = clarke_wright_randomized(h, customers_all, D, max_time=max_time, seed=seed, noise=1e-3)

            for seq_list in part_routes:
                # remove depot-only nonsense
                cust = set(seq_list[1:-1])
                if len(cust) == 0:
                    continue
                seq = tuple(seq_list)
                t = route_time_hours(seq_list, D)
                if t <= max_time + 1e-9:
                    key = (hub_name, seq)
                    if key not in seen:
                        seen.add(key)
                        routes.append({
                            "hub": hub_name,
                            "seq": seq_list[:],
                            "time": float(t),
                            "customers": set(cust),
                        })

    return routes


def solve_q4_bonus(cities, D, idx, hub_candidates,
                  p=N_HUBS_TO_OPEN,
                  main_trucks=MAIN_TRUCKS_AVAILABLE,
                  main_shift=MAIN_SHIFT_HOURS_Q4,
                  express_shift=EXPRESS_SHIFT_HOURS_Q4,
                  vm=MAIN_SPEED_KMPH,
                  ve=EXPRESS_SPEED_KMPH,
                  pool_routes_per_hub=40,
                  verbose=True):
    """
    Route-based Location–Routing MILP:
      - open p hubs
      - choose <= main_trucks main-line routes (each <= main_shift by construction)
      - cover every LED exactly once, except a city that is opened as a hub can be considered served locally
      - express trip between any two opened hubs must be <= express_shift
      - minimize Z >= max(selected route durations, express times between opened hubs)

    Returns solution dict with opened hubs, selected routes, Z, etc.


    # Build route pool
    route_pool = generate_route_pool(
        cities, D, idx, hub_candidates,
        max_time=main_shift,
        n_random_partitions_per_hub=pool_routes_per_hub
    )

    # Candidate hub indices
    H = [idx[h] for h in hub_candidates]
    Hset = set(hub_candidates)

    # Express pairs + times (undirected guarded)
    pairs = list(itertools.combinations(hub_candidates, 2))
    te = {}
    for a, b in pairs:
        ia, ib = idx[a], idx[b]
        dist_und = max(float(D[ia, ib]), float(D[ib, ia]))
        te[a, b] = dist_und / ve

    m = gp.Model("Q4_Bonus_LRP_MinMax")
    if not verbose:
        m.Params.OutputFlag = 0

    # Variables
    y = m.addVars(hub_candidates, vtype=GRB.BINARY, name="y")  # open hubs
    s = m.addVars(range(len(route_pool)), vtype=GRB.BINARY, name="s")  # select route
    u = m.addVars(pairs, vtype=GRB.BINARY, name="u")  # u_ab = y_a*y_b
    Z = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="Z")

    # Objective: minimize longest delivery time
    m.setObjective(Z, GRB.MINIMIZE)

    # Open exactly p hubs
    m.addConstr(gp.quicksum(y[h] for h in hub_candidates) == p, name="open_p")

    # Truck limit on main lines
    m.addConstr(gp.quicksum(s[r] for r in range(len(route_pool))) <= main_trucks, name="truck_limit")

    # Link routes to opened hubs
    for r, rr in enumerate(route_pool):
        m.addConstr(s[r] <= y[rr["hub"]], name=f"route_open_link_{r}")

    # Coverage:
    # - if city i is an opened hub (and i in candidates), we treat its LED as served locally by y[i]
    # - otherwise it must appear in exactly one selected route's customer set
    for city in cities:
        i = idx[city]
        cover_expr = gp.quicksum(s[r] for r, rr in enumerate(route_pool) if i in rr["customers"])
        if city in Hset:
            m.addConstr(cover_expr + y[city] == 1, name=f"cover_{city}")
        else:
            m.addConstr(cover_expr == 1, name=f"cover_{city}")

    # Min-max constraints for selected routes: time_r * s_r <= Z
    for r, rr in enumerate(route_pool):
        m.addConstr(rr["time"] * s[r] <= Z, name=f"max_main_{r}")

    # Express linearization and min-max + feasibility (<=12h)
    for (a, b) in pairs:
        m.addConstr(u[a, b] <= y[a], name=f"u_le_y1_{a}_{b}")
        m.addConstr(u[a, b] <= y[b], name=f"u_le_y2_{a}_{b}")
        m.addConstr(u[a, b] >= y[a] + y[b] - 1, name=f"u_ge_{a}_{b}")

        # min-max objective coupling
        m.addConstr(te[a, b] * u[a, b] <= Z, name=f"max_expr_{a}_{b}")

        # express shift feasibility (12h cap)
        m.addConstr(te[a, b] * u[a, b] <= express_shift + 1e-9, name=f"expr_shift_{a}_{b}")

    m.optimize()

    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Q4 bonus model not optimal. Status={m.Status}")

    opened = [h for h in hub_candidates if y[h].X > 0.5]
    chosen_routes = [route_pool[r] for r in range(len(route_pool)) if s[r].X > 0.5]

    main_max = max((rr["time"] for rr in chosen_routes), default=0.0)
    expr_max = 0.0
    for (a, b), t in te.items():
        if u[a, b].X > 0.5:
            expr_max = max(expr_max, t)

    return {
        "Z": float(Z.X),
        "opened_hubs": opened,
        "routes": chosen_routes,
        "num_trucks": len(chosen_routes),
        "main_max": float(main_max),
        "express_max": float(expr_max),
        "route_pool_size": len(route_pool),
    }

"""
"""
def print_q4_results(sol, cities, D, idx):
    print("\n===== Q4 (BONUS) RESULTS =====")
    print(f"Opened hubs (p=4): {sorted(sol['opened_hubs'])}")
    print(f"Objective Z (longest delivery time) = {sol['Z']:.2f} hours")
    print(f"  - Max selected main-line route duration = {sol['main_max']:.2f} hours (cap 8h)")
    print(f"  - Max express hub-hub time = {sol['express_max']:.2f} hours (cap 12h)")
    print(f"Main-line trucks used = {sol['num_trucks']} (limit 20)")
    print(f"Route pool size = {sol['route_pool_size']}")

    # Print routes grouped by hub
    by_hub = {}
    for rr in sol["routes"]:
        by_hub.setdefault(rr["hub"], []).append(rr)

    for hub in sorted(by_hub):
        print(f"\nHub {hub}:")
        for k, rr in enumerate(by_hub[hub], start=1):
            names = [cities[i] for i in rr["seq"]]
            print(f"  Route {k:02d} | {rr['time']:5.2f} h | " + " -> ".join(names))
"""

def print_q1_results(hubs, Z, main_max, express_max, assignment):
    print("\n===== Q1 RESULTS =====")
    print(f"Chosen 4 CESH (dataset names): {hubs}")
    print(f"Objective (minimized max single-trip time) = {Z:.2f} hours")
    print(f"  - Max LED->CESH main-line time = {main_max:.2f} hours")
    print(f"  - Max CESH->CESH express-line time = {express_max:.2f} hours")
    print("\nAssignments (LED city -> assigned CESH):")

    grouped = {}
    for city, hub in assignment.items():
        grouped.setdefault(hub, []).append(city)

    for hub in hubs:
        group = sorted(grouped.get(hub, []))
        print(f"  {hub}: {', '.join(group)}")


def print_q2_results(routes_by_hub, cities, D):
    print("\n===== Q2 RESULTS (Savings-only Routing) =====")
    total_trucks = 0
    total_hours = 0.0

    for hub, routes in routes_by_hub.items():
        print(f"\nHub {hub}:")
        if not routes:
            print("  (No assigned LEDs that require routing.)")
            continue

        total_trucks += len(routes)
        for r_i, route in enumerate(routes, start=1):
            hrs = route_time_hours(route, D)
            total_hours += hrs
            names = [cities[i] for i in route]
            print(f"  Route {r_i:02d} | {hrs:5.2f} hours | {' -> '.join(names)}")

    print("\nSummary:")
    print(f"  Trucks used (routes) = {total_trucks}")
    print(f"  Total travel duration = {total_hours:.2f} hours")
    print(f"  Max allowed per route = {MAX_ROUTE_HOURS:.2f} hours")




def main():
    cities, D, idx = load_distance_matrix(EXCEL_PATH)

    hub_candidates_dataset = match_hub_candidates(cities, CANDIDATE_CITIES_RAW)
    if len(hub_candidates_dataset) < N_HUBS_TO_OPEN:
        raise ValueError(f"Not enough matched candidates: {hub_candidates_dataset}")

    # Build and solve Q1 MILP with solution pool enabled
    m, y, x, Z, H, H_names = build_q1_model(
        cities, D, idx,
        hub_candidates_dataset=hub_candidates_dataset,
        p=N_HUBS_TO_OPEN,
        vm=MAIN_SPEED_KMPH,
        ve=EXPRESS_SPEED_KMPH,
        verbose=True,
        pool_solutions=POOL_SOLUTIONS
    )

    m.optimize()

    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Q1 MILP not optimal. Status={m.Status}")

    Z_star = float(Z.X)
    solcount = int(m.SolCount)
    print(f"\n[Q1] Optimal Z* = {Z_star:.6f} hours")
    print(f"[Q1] Solutions in pool = {solcount}")

    # Collect distinct hub sets among pool solutions that are optimal (within tolerance)
    hub_sets = []
    seen = set()

    for s in range(solcount):
        hubs = extract_hub_set_from_pool_solution(m, y, H, cities, s)
        key = tuple(hubs)
        if key in seen:
            continue
        seen.add(key)

        # Verify Q1 value using nearest assignment (for clean clustering + consistent eval)
        assignment = nearest_assignment(cities, D, idx, hubs)
        Z_eval, main_max, express_max = q1_components(cities, D, idx, hubs, assignment)

        if abs(Z_eval - Z_star) <= Z_TOL:
            hub_sets.append((hubs, assignment, Z_eval, main_max, express_max))

    if not hub_sets:
        raise RuntimeError("No Q1-optimal hub sets extracted from solution pool. Increase pool size or relax Z_TOL.")

    print(f"[Q1] Distinct Q1-optimal hub sets extracted = {len(hub_sets)}")

    # Tie-break by Q2: lexicographic (min trucks, then min total hours)
    best = None
    best_routes = None

    for hubs, assignment, Z_eval, main_max, express_max in hub_sets:
        routes_by_hub, trucks, total_hours = solve_q2(hubs, assignment, cities, D, idx)
        key = (trucks, total_hours)

        if best is None or key < best["key"]:
            best = {
                "hubs": hubs,
                "assignment": assignment,
                "Z": Z_eval,
                "main_max": main_max,
                "express_max": express_max,
                "trucks": trucks,
                "total_hours": total_hours,
                "key": key,
            }
            best_routes = routes_by_hub

    # Report chosen solution
    print("\n[Selection among Q1-optimal solutions via solution pool]")
    print(f"  Chosen hubs: {best['hubs']}")
    print(f"  Q1 Z = {best['Z']:.4f} (main_max={best['main_max']:.4f}, express_max={best['express_max']:.4f})")
    print(f"  Q2 trucks = {best['trucks']}, total_hours = {best['total_hours']:.2f}")

    print_q1_results(best["hubs"], best["Z"], best["main_max"], best["express_max"], best["assignment"])
    print_q2_results(best_routes, cities, D)

    # Q3: example analyses
    # Q3: example analyses (use the chosen best Q2 routes!)
    X_star = sum(len(v) for v in best_routes.values())
    
    q3_analysis(
        best_routes, cities, D, idx,
        X_less_list=[X_star - 1, X_star - 2],
        X_more_list=[X_star + 1, X_star + 2],
        verbose_sched=False
    )



if __name__ == "__main__":
    main()
