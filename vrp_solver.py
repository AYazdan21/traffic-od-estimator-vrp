from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np

def calculate_demands(od_pairs, od_matrix_flat, num_nodes):
    """
    Calculates the total demand at each destination node by summing up 
    all trips arriving at that node from any origin.
    """
    demands = np.zeros(num_nodes)
    for idx, (origin, dest) in enumerate(od_pairs):
        demands[dest] += od_matrix_flat[idx]
    return demands

class VRPSolver:
    def __init__(self, distance_matrix, demands, num_vehicles, vehicle_capacity, depot_index=0):
        self.data = {}
        
        self.data['distance_matrix'] = [[int(d) for d in row] for row in distance_matrix]
        self.data['demands'] = [int(d) for d in demands]
        self.data['num_vehicles'] = num_vehicles
        self.data['vehicle_capacities'] = [vehicle_capacity] * num_vehicles
        self.data['depot'] = depot_index
        
    def solve(self):
        manager = pywrapcp.RoutingIndexManager(
            len(self.data['distance_matrix']),
            self.data['num_vehicles'],
            self.data['depot']
        )
        
        routing = pywrapcp.RoutingModel(manager)
        
        # Create and register a transit callback
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return self.data['distance_matrix'][from_node][to_node]
            
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        
        # Define cost of each arc
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Add Capacity constraint
        def demand_callback(from_index):
            from_node = manager.IndexToNode(from_index)
            return self.data['demands'][from_node]
            
        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        
        routing.AddDimensionWithVehicleCapacity(
            demand_callback_index,
            0,  # vehicles cannot be over capacity
            self.data['vehicle_capacities'],  # vehicle maximum capacities
            True,  # start cumul to zero
            'Capacity'
        )
        
        # Setting first solution heuristic
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        
        # Add local search metaheuristics for better solutions
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        # Time limit 
        search_parameters.time_limit.FromSeconds(2) 
        
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            return self._extract_solution(manager, routing, solution)
        else:
            raise Exception("No solution found for VRP! Vehicle capacity might be too small to cover the demand.")

    def _extract_solution(self, manager, routing, solution):
        total_distance = 0
        total_load = 0
        routes = []
        
        for vehicle_id in range(self.data['num_vehicles']):
            index = routing.Start(vehicle_id)
            plan_output = []
            route_distance = 0
            route_load = 0
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                route_load += self.data['demands'][node_index]
                plan_output.append(node_index)
                
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                route_distance += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
                
            node_index = manager.IndexToNode(index)
            plan_output.append(node_index)
            
            routes.append({
                "vehicle_id": vehicle_id,
                "route": plan_output,
                "distance": route_distance,
                "load": route_load
            })
            
            total_distance += route_distance
            total_load += route_load
            
        return {
            "status": "Optimal/Feasible",
            "total_distance": total_distance,
            "total_load": total_load,
            "routes": routes
        }

if __name__ == "__main__":
    print("Testing VRP Solver...")

    dist_matrix = [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0]
    ]

    demands = [0, 5, 5, 5]
    
    solver = VRPSolver(dist_matrix, demands, num_vehicles=2, vehicle_capacity=10)
    result = solver.solve()
    
    print(f"VRP Solved successfully! Total Fleet Distance: {result['total_distance']}")
    for route in result['routes']:
        print(f"Vehicle {route['vehicle_id']}: Path {route['route']} | Load: {route['load']} | Dist: {route['distance']}")
