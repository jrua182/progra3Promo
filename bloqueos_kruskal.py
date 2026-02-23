#!/usr/bin/env python3
"""
Opcional 1 - Simulación de Bloqueos y Conexiones Alternativas
------------------------------------------------------------
Este script trabaja sobre el mismo dataset del TP (amistades.json, usuarios.json).

Idea:
1) "Bloqueo" = eliminar una arista (u,v) del grafo de amistades.
2) Ejecutar Floyd-Warshall sobre el grafo resultante.
   - Si dist[u][v] < INF => existe camino alternativo: el grafo sigue conexo.
   - Si dist[u][v] == INF => no existe camino alternativo: el grafo se desconectó.
3) Si NO es conexo: proponer un conjunto mínimo de nuevas conexiones (k-1)
   conectando las componentes en cadena.

Criterio de selección de candidato por componente (Floyd-Warshall):
- Se calcula la CENTRALIDAD de cada nodo dentro de su componente:
  suma de distancias hacia todos los demás nodos del mismo componente.
- El candidato de cada componente es el nodo con MENOR suma de distancias
  (el más "central"), lo que lo hace el mejor punto de reconexión.
- Si la componente tiene un único nodo, ese mismo es el candidato.

Ventaja de Floyd-Warshall sobre Kruskal+DSU:
- Proporciona las distancias mínimas entre TODOS los pares de nodos,
  no solo la información de conectividad binaria.
- Permite detectar si existe un camino alternativo y cuánto cuesta.
- La selección de candidatos considera la estructura interna de cada
  componente (centralidad), no solo la arista más barata del subárbol.

Uso:
  python3 bloqueos_kruskal.py --data-dir . --block-u 0 --block-v 1

Si no se pasa bloqueo por parámetros, usa un caso demo.

Formato de datos (JSON)
- usuarios.json: lista de usuarios
    [
        {
            "id": int,
            "nombre": str,
            "apellido": str,
            "intereses": List[str],
            "tiempo_max": int
        },
        ...
    ]

- amistades.json: lista de amistades (aristas no dirigidas con costo)
    [
        { "u": int, "v": int, "costo": int },
        ...
    ]
    Nota: (u,v) se interpreta como arista no dirigida; el bloqueo elimina todas las ocurrencias del par.

Resumen del algoritmo
1) Cargar datos (usuarios y amistades) y determinar n (cantidad de nodos por id máximo + 1).
2) Elegir bloqueo (u,v) y eliminar todas sus ocurrencias del conjunto de aristas.
3) Ejecutar Floyd-Warshall sobre el grafo resultante para obtener dist[i][j] para todo par.
4) Analizar dist[block_u][block_v]:
   - < INF => existe camino alternativo (red conexa); reportar costo del camino alternativo.
   - == INF => no hay camino alternativo (red desconectada).
5) Detectar componentes conexas a partir de la matriz de distancias.
6) Elegir candidato por componente: nodo con menor suma de distancias internas (más central).
7) Proponer k-1 nuevas conexiones conectando candidatos consecutivos (cadena de componentes).
8) Validar: unir las aristas propuestas y verificar que el grafo quede conexo.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Alias de tipos para mayor claridad
# Mapa de componentes: root (representante) -> lista de nodos (ids de usuario)
ComponentMap = Dict[int, List[int]]

# Valor centinela para distancia infinita (sin camino)
INF = float("inf")


@dataclass(frozen=True)
class Edge:
    """Estructura de datos para una arista no dirigida con costo.

    Campos:
    - u: id del usuario extremo 1
    - v: id del usuario extremo 2
    - cost: peso/costo de la conexión (clave 'costo' en amistades.json)
    """
    u: int
    v: int
    cost: int


def load_edges(path: Path) -> List[Edge]:
    """Lee amistades desde JSON y retorna una lista de aristas Edge(u, v, cost)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Edge(int(e["u"]), int(e["v"]), int(e["costo"])) for e in data]


def load_users(path: Path) -> Dict[int, dict]:
    """Carga usuarios desde JSON y retorna un dict id -> datos de usuario."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(u["id"]): u for u in data}


def infer_n_vertices(users: Dict[int, dict], edges: List[Edge]) -> int:
    """Infere el número de vértices como max(id) observado + 1."""
    max_id = -1
    if users:
        max_id = max(max_id, max(users.keys()))
    if edges:
        max_id = max(max_id, max(max(e.u, e.v) for e in edges))
    return max_id + 1


def normalize_pair(a: int, b: int) -> Tuple[int, int]:
    """Normaliza un par (a,b) de arista no dirigida: (min, max)."""
    return (a, b) if a <= b else (b, a)


def apply_block(edges: List[Edge], block_u: int, block_v: int) -> Tuple[List[Edge], bool]:
    """Elimina una arista no dirigida (u,v). Si hay múltiples con mismo par, elimina todas."""
    target = normalize_pair(block_u, block_v)
    out: List[Edge] = []
    removed = False
    for e in edges:
        if normalize_pair(e.u, e.v) == target:
            removed = True
            continue
        out.append(e)
    return out, removed


def floyd_warshall(n: int, edges: List[Edge]) -> Tuple[List[List[float]], List[List[Optional[int]]]]:
    """
    Algoritmo de Floyd-Warshall: caminos de costo mínimo entre todos los pares de nodos.

    Programación Dinámica:
    - Estado: dist[i][j] = costo mínimo para ir del nodo i al nodo j.
    - Transición: dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
      para cada nodo intermedio k (en orden de 0 a n-1).
    - La idea es que si pasar por k mejora el camino de i a j, se actualiza.

    Reconstrucción de caminos:
    - next[i][j] = primer nodo a visitar al salir de i en dirección a j.
    - Se inicializa con next[i][j] = j para toda arista directa.
    - Cuando dist[i][j] se mejora pasando por k, next[i][j] = next[i][k].
    - Permite reconstruir el camino completo en O(n) usando reconstruct_path().

    Complejidad: O(n³) en tiempo, O(n²) en espacio.

    Inputs:
        n     -- número de nodos (vértices numerados 0..n-1)
        edges -- aristas del grafo (no dirigidas, con costo)
    Output:
        dist  -- matriz n×n de costos mínimos (INF si no hay camino)
        next  -- matriz n×n de predecesores para reconstruir caminos (None si no hay camino)
    """
    # Inicialización: sin camino conocido entre distintos nodos
    dist: List[List[float]] = [[INF] * n for _ in range(n)]
    next_node: List[List[Optional[int]]] = [[None] * n for _ in range(n)]

    # Distancia de cada nodo a sí mismo es 0
    for i in range(n):
        dist[i][i] = 0.0
        next_node[i][i] = i

    # Cargar aristas directas (grafo no dirigido: ambas direcciones)
    for e in edges:
        if e.cost < dist[e.u][e.v]:
            dist[e.u][e.v] = float(e.cost)
            dist[e.v][e.u] = float(e.cost)
            next_node[e.u][e.v] = e.v
            next_node[e.v][e.u] = e.u

    # Relajación: para cada nodo intermedio k, actualizar todos los pares (i, j)
    for k in range(n):
        for i in range(n):
            if dist[i][k] == INF:
                continue  # Poda: si no hay camino de i a k, no hay mejora posible
            for j in range(n):
                via_k = dist[i][k] + dist[k][j]
                if via_k < dist[i][j]:
                    dist[i][j] = via_k
                    next_node[i][j] = next_node[i][k]  # El siguiente paso hacia j es el mismo que hacia k

    return dist, next_node


def reconstruct_path(next_node: List[List[Optional[int]]], u: int, v: int) -> List[int]:
    """
    Reconstruye el camino mínimo de u a v usando la matriz next de Floyd-Warshall.

    Sigue la cadena next[u][v] -> next[next[u][v]][v] -> ... hasta llegar a v.

    Inputs:
        next_node -- matriz de predecesores (salida de floyd_warshall)
        u, v      -- nodos origen y destino
    Output:
        Lista de nodos que forman el camino de u a v (inclusive).
        Lista vacía si no existe camino.
    """
    if next_node[u][v] is None:
        return []
    path = [u]
    current = u
    while current != v:
        current = next_node[current][v]
        path.append(current)
    return path


def find_components_floyd(n: int, dist: List[List[float]]) -> ComponentMap:
    """
    Detecta componentes conexas a partir de la matriz de distancias de Floyd-Warshall.

    Dos nodos i y j pertenecen a la misma componente si y solo si dist[i][j] < INF.
    El primer nodo no asignado encontrado actúa como representante (root) de su componente.

    Inputs:
        n    -- número de nodos
        dist -- matriz de distancias mínimas (salida de floyd_warshall)
    Output:
        ComponentMap: Dict[root, List[nodos_en_componente]]
    """
    assigned: Dict[int, int] = {}   # nodo -> root de su componente
    components: ComponentMap = {}

    for i in range(n):
        if i in assigned:
            continue
        # i es el representante de una nueva componente
        assigned[i] = i
        components[i] = [i]
        for j in range(i + 1, n):
            if j not in assigned and dist[i][j] < INF:
                assigned[j] = i
                components[i].append(j)

    return components


def pick_candidate_by_centrality(
    components: ComponentMap, dist: List[List[float]]
) -> Dict[int, int]:
    """
    Selecciona el nodo más central de cada componente como candidato de reconexión.

    Centralidad de un nodo v = suma de distancias desde v hacia todos los demás
    nodos de su misma componente. El nodo con menor centralidad es el más
    "céntrico" dentro del componente y por ende el mejor punto de reconexión.

    Para componentes de un solo nodo, ese mismo nodo es el candidato.

    Inputs:
        components -- mapa root -> lista de nodos
        dist       -- matriz de Floyd-Warshall
    Output:
        Dict[root -> candidate_id]
    """
    candidates: Dict[int, int] = {}
    for root, nodes in components.items():
        if len(nodes) == 1:
            candidates[root] = nodes[0]
            continue
        # Calcular la suma de distancias de cada nodo hacia el resto de su componente
        candidates[root] = min(
            nodes,
            key=lambda v: sum(dist[v][u] for u in nodes if u != v),
        )
    return candidates


def propose_min_new_connections(
    component_roots: List[int],
    candidates: Dict[int, int],
    components: ComponentMap,
) -> List[Tuple[int, int]]:
    """
    Construye k-1 nuevas conexiones conectando candidatos consecutivos en cadena.

    Conecta C1<->C2, C2<->C3, ..., C(k-1)<->Ck usando los candidatos elegidos.

    Inputs:
        component_roots -- raíces ordenadas de las componentes
        candidates      -- root -> nodo candidato de esa componente
        components      -- root -> lista de nodos
    Output:
        Lista de pares (u, v) que representan las nuevas conexiones sugeridas.
    """
    if len(component_roots) <= 1:
        return []
    new_edges: List[Tuple[int, int]] = []
    for i in range(len(component_roots) - 1):
        a_root = component_roots[i]
        b_root = component_roots[i + 1]
        a = candidates[a_root]
        b = candidates[b_root]
        if a == b:
            nodes_b = sorted(components.get(b_root, []))
            for nb in nodes_b:
                if nb != a:
                    b = nb
                    break
        new_edges.append((a, b))
    return new_edges


def pretty_user(users: Dict[int, dict], uid: int) -> str:
    """Devuelve una representación amigable del usuario por id."""
    u = users.get(uid)
    if not u:
        return f"Usuario#{uid}"
    return f'{u.get("nombre", "?")} {u.get("apellido", "?")} (id={uid})'


def _validate_connectivity(n: int, edges: List[Edge], new_edges: List[Tuple[int, int]]) -> bool:
    """Valida si el grafo queda conexo al agregar new_edges mediante BFS."""
    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    for e in edges:
        adj[e.u].append(e.v)
        adj[e.v].append(e.u)
    for (a, b) in new_edges:
        adj[a].append(b)
        adj[b].append(a)

    # BFS desde el nodo 0
    visited = set()
    queue = [0]
    while queue:
        node = queue.pop()
        if node in visited:
            continue
        visited.add(node)
        queue.extend(adj[node])

    return len(visited) == n


def run(data_dir: Path, block_u: Optional[int], block_v: Optional[int], simple: bool = False) -> None:
    """
    Orquesta la simulación completa usando Floyd-Warshall.

    Inputs: data_dir (Path), block_u/block_v (Optional[int]), simple (bool)
    Output: imprime estado de conectividad y propuesta de reconexión.
    """
    amist_path = data_dir / "amistades.json"
    users_path = data_dir / "usuarios.json"

    if not amist_path.exists():
        raise FileNotFoundError(f"No se encontró amistades.json en: {amist_path}")
    if not users_path.exists():
        raise FileNotFoundError(f"No se encontró usuarios.json en: {users_path}")

    # 1) Cargar datos
    edges = load_edges(amist_path)
    users = load_users(users_path)
    n = infer_n_vertices(users, edges)

    # 2) Elegir bloqueo
    if block_u is None or block_v is None:
        if edges:
            block_u, block_v = edges[0].u, edges[0].v
        else:
            block_u, block_v = 0, 0
        if not simple:
            print(f"[DEMO] No se indicó bloqueo. Se bloquea la arista: ({block_u}, {block_v})")

    # 3) Aplicar bloqueo
    edges_after, removed = apply_block(edges, block_u, block_v)

    if not simple:
        print("=== Opcional 1: Simulación de Bloqueos (Floyd-Warshall) ===")
        print(f"Nodos (usuarios) detectados : {n}")
        print(f"Aristas originales          : {len(edges)} | Tras bloqueo: {len(edges_after)}")
        print(
            f"Bloqueo solicitado          : ({block_u}, {block_v}) -> "
            f"{'ELIMINADA' if removed else 'NO ENCONTRADA (sin cambios)'}"
        )
        if removed:
            print(f"  Bloqueo entre: {pretty_user(users, block_u)}  <->  {pretty_user(users, block_v)}")

    # 4) Floyd-Warshall sobre el grafo tras el bloqueo
    dist, next_node = floyd_warshall(n, edges_after)

    # 5) Analizar la distancia entre los nodos bloqueados
    dist_bloqueados = dist[block_u][block_v]

    if simple:
        comps = find_components_floyd(n, dist)
        k = len(comps)
        print(f"Componentes: {k}")
        if k == 1:
            print("Conexo")
            return
        candidates = pick_candidate_by_centrality(comps, dist)
        roots_sorted = sorted(comps.keys())
        new_edges = propose_min_new_connections(roots_sorted, candidates, comps)
        print(f"Nuevas conexiones sugeridas (k-1={k-1}): {new_edges}")
        return

    if not simple:
        print("\n--- Resultado Floyd-Warshall ---")
        if dist_bloqueados < INF:
            camino = reconstruct_path(next_node, block_u, block_v)
            camino_str = " -> ".join(
                f"{nodo} ({pretty_user(users, nodo)})" for nodo in camino
            )
            print(
                f"✅ Existe camino alternativo entre {block_u} y {block_v}. "
                f"Costo total: {dist_bloqueados:.0f}"
            )
            print(f"   Ruta: {camino_str}")
            print("   La red sigue siendo completamente conexa.")
        else:
            print(
                f"❌ No existe camino alternativo entre {block_u} y {block_v}. "
                "La red quedó desconectada."
            )

    # Si la red sigue conexa, no hace falta proponer reconexiones
    if dist_bloqueados < INF:
        if not simple:
            print("\nNo se requieren reconexiones.")
        return

    # 6) Detectar componentes usando la matriz de Floyd
    comps = find_components_floyd(n, dist)
    k = len(comps)

    if not simple:
        print(f"\nComponentes encontradas: {k}")

    # 7) Candidato por componente: nodo más central (menor suma de distancias internas)
    candidates = pick_candidate_by_centrality(comps, dist)
    roots_sorted = sorted(comps.keys())

    if not simple:
        print("\n--- Componentes, candidatos y centralidad ---")
        for root in roots_sorted:
            nodes = comps[root]
            cand = candidates[root]
            if len(nodes) > 1:
                centralidad = sum(dist[cand][u] for u in nodes if u != cand)
                print(
                    f"  Componente root={root} | tamaño={len(nodes)} | "
                    f"candidato={cand} ({pretty_user(users, cand)}) | "
                    f"centralidad={centralidad:.1f} | nodos={nodes}"
                )
            else:
                print(
                    f"  Componente root={root} | tamaño=1 | "
                    f"candidato={cand} ({pretty_user(users, cand)}) | nodo aislado"
                )

    # 8) Proponer k-1 nuevas conexiones
    new_edges = propose_min_new_connections(roots_sorted, candidates, comps)

    if not simple:
        print(f"\n--- Propuesta de nuevas conexiones mínimas (k-1={k-1}) ---")
        print(f"Se requieren al menos {k-1} nuevas conexiones.")
        for (a, b) in new_edges:
            print(f"  + Conectar {a} ({pretty_user(users, a)})  <->  {b} ({pretty_user(users, b)})")

    # 9) Validación: BFS sobre el grafo con las nuevas aristas
    conexo = _validate_connectivity(n, edges_after, new_edges)
    if not simple:
        if conexo:
            print("\n✅ Validación: agregando las conexiones propuestas, el grafo queda conexo.")
        else:
            print("\n⚠️  Validación: el grafo aún no quedó conexo (revisar candidatos o datos).")


def main() -> None:
    """Punto de entrada CLI."""
    parser = argparse.ArgumentParser(description="Opcional 1: Bloqueos + reconexión mínima (Floyd-Warshall).")
    parser.add_argument("--data-dir", type=str, default=".", help="Carpeta con usuarios.json y amistades.json.")
    parser.add_argument("--block-u", type=int, default=None, help="Extremo u de la arista a bloquear.")
    parser.add_argument("--block-v", type=int, default=None, help="Extremo v de la arista a bloquear.")
    parser.add_argument("--simple", action="store_true", help="Salida resumida.")
    args = parser.parse_args()

    run(Path(args.data_dir), args.block_u, args.block_v, args.simple)


if __name__ == "__main__":
    main()
