# Perishable Emergency Logistics Network Optimization

## Overview
This project designs an optimized distribution network for perishable emergency supplies in disaster scenarios across Turkey.

The network consists of:
- Local Emergency Depots (LEDs)
- Central Emergency Storage Hubs (CESHs)

The goal is to ensure rapid and reliable delivery while preserving the quality of temperature-sensitive supplies.

---

## Objectives
- Minimize maximum delivery time (critical for perishability)
- Optimize hub locations
- Design efficient vehicle routes
- Analyze system performance under resource constraints

---

## Problem Description
The system includes:
- 40 cities (LEDs)
- 12 candidate hub locations (CESHs)

Each LED must be assigned to one hub, and deliveries must respect strict time limits due to the perishable nature of supplies.

---

## Models & Methods

### 1. Hub Location Model (Min-Max MILP)
- Select 4 hubs
- Minimize maximum travel time
- Solved using Gurobi
- Multiple optimal solutions explored using solution pool

### 2. Vehicle Routing Problem (VRP)
- Clarke-Wright Savings Heuristic
- Route duration ≤ 12 hours
- Objective:
  - Minimize number of trucks
  - Minimize total travel time

### 3. Sensitivity Analysis
- Evaluated system under:
  - Reduced fleet size
  - Increased fleet size
- Analyzed trade-offs between feasibility and efficiency

### 4. Integrated Location-Routing (Bonus)
- Combined hub selection and routing decisions
- Used sweep heuristic
- Evaluated solutions based on max delivery time

---

## Technologies Used
- Python
- Gurobi (gurobipy)
- Pandas, NumPy
- Heuristic algorithms (Clarke-Wright, Sweep)

---

## How to Run
1. Install dependencies:
```bash
pip install gurobipy pandas numpy
```

2. Place dataset in the data folder  

3. Run:
```bash
python location_routing_model.py
```

---

## Key Insights
- Optimal hub locations balance regional coverage and travel time
- Routing constraints (12-hour limit) significantly impact fleet size
- Reducing trucks leads to infeasible schedules
- Increasing trucks improves flexibility but increases total distance
- Integrated models provide more realistic solutions

---

## Industrial Engineering Perspective
This project demonstrates:
- Facility location optimization
- Vehicle routing (VRP)
- Heuristic methods for large-scale problems
- Sensitivity and feasibility analysis
- Integrated decision-making in logistics systems

---

## 📌 Notes
This project combines exact optimization (MILP) and heuristic methods to solve a real-world emergency logistics problem, reflecting practical industrial engineering applications.
