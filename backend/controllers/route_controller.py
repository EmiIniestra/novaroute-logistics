from backend.services.route_service import RouteService, ALGORITHMS, COST_METRICS


class RouteController:
    """Recibe solicitudes de Streamlit y llama al servicio."""

    def __init__(self):
        self.service = RouteService()

    def list_nodes(self):
        return self.service.get_nodes()

    def get_graph(self):
        return self.service.graph

    def list_algorithms(self):
        return ALGORITHMS

    def list_cost_metrics(self):
        return COST_METRICS

    def search_route(self, algorithm, start, goal, cost_metric="distance_km"):
        return self.service.search_route(algorithm, start, goal, cost_metric)

    def get_history(self, limit=20):
        return self.service.get_history(limit)

    def persistence_available(self):
        return self.service.persistence_available