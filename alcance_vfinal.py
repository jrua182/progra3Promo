from dataclasses import dataclass
from typing import List, Dict, Set, Tuple
import random


@dataclass(frozen=True)
class User:
    id: int
    intereses: Set[int]


@dataclass(frozen=True)
class Interes:
    id: int
    nombre: str
    costo: int


def simular_red_social(
    n_users: int = 1000
) -> Tuple[List[User], List[Interes]]:

    rng = random.Random()

    nombres_intereses = [
        "Deportes", "Tecnología", "Salud", "Finanzas", "Viajes",
        "Moda", "Música", "Gaming", "Educación", "Cine", "Programación",
        "Cocina", "Fitness", "Autos", "Política", "Arte",
        "Ciencia", "Mascotas", "Inversiones", "Marketing"
    ]

    # Costos grandes y aleatorios (ej: Deportes 100, Tecnología 300, Salud 40, etc.)
    intereses = [
        Interes(i, nombre, rng.randint(40, 400))
        for i, nombre in enumerate(nombres_intereses)
    ]

    users: List[User] = []
    for uid in range(n_users):
        k = rng.randint(1, 5)
        its = set(rng.sample(range(len(intereses)), k))
        users.append(User(uid, its))

    return users, intereses


def indexar_usuarios_por_interes(users: List[User], n_intereses: int) -> Dict[int, Set[int]]:
    """interes_id -> set(user_id)"""
    idx: Dict[int, Set[int]] = {i: set() for i in range(n_intereses)}
    for u in users:
        for it in u.intereses:
            idx[it].add(u.id)
    return idx


def backtracking_max_cobertura(
    intereses: List[Interes],
    usuarios_por_interes: Dict[int, Set[int]],
    presupuesto_max: int,
    total_usuarios: int,
) -> None:
    """
    Backtracking: Suma de Subconjuntos para maximizar cobertura de usuarios.

    Estrategia:
    - Explora sistemáticamente todos los subconjuntos de intereses cuyo costo
      total no supera el presupuesto_max (variante del problema Suma de Subconjuntos).
    - En cada nivel del árbol de recursión decide si INCLUIR o EXCLUIR el interés actual.
    - Garantiza la solución ÓPTIMA, a diferencia del enfoque Greedy.

    Podas aplicadas:
    1. Poda de factibilidad: si agregar el interés supera el presupuesto, no se explora
       la rama de inclusión.
    2. Poda por cota optimista: si incluso tomando todos los intereses restantes que caben
       en el presupuesto no se supera la mejor cobertura encontrada, se abandona la rama.

    Ventaja sobre Greedy:
    - El Greedy elige localmente (mejor ratio usuarios/costo) y puede fallar cuando los
      intereses tienen usuarios que se SOLAPAN entre categorías.
    - El Backtracking evalúa la cobertura real (unión de conjuntos) para cada combinación.
    """

    # Ordenar por costo ascendente para agotar el presupuesto más lentamente
    # y permitir que la cota optimista sea más ajustada en ramas tempranas.
    intereses_ord = sorted(intereses, key=lambda i: i.costo)

    # Estado mutable compartido entre llamadas recursivas
    mejor: Dict = {"cobertura": 0, "seleccion": [], "costo": 0, "llamadas": 0}

    def _cota_optimista(idx: int, alcanzados: Set[int], costo_actual: int) -> int:
        """
        Cota superior de cobertura alcanzable desde este punto.
        Asume que se pueden tomar todos los intereses restantes que quepan en el presupuesto.
        Si esta cota no supera la mejor solución conocida, la rama se poda.
        """
        potencial = set(alcanzados)
        for i in range(idx, len(intereses_ord)):
            it = intereses_ord[i]
            if costo_actual + it.costo <= presupuesto_max:
                potencial |= usuarios_por_interes[it.id]
        return len(potencial)

    def _backtrack(idx: int, costo_actual: int, alcanzados: Set[int], seleccion: List[Interes]) -> None:
        mejor["llamadas"] += 1

        # Actualizar la mejor solución encontrada hasta ahora
        if len(alcanzados) > mejor["cobertura"]:
            mejor["cobertura"] = len(alcanzados)
            mejor["seleccion"] = seleccion[:]
            mejor["costo"] = costo_actual

        # Caso base: se procesaron todos los intereses
        if idx == len(intereses_ord):
            return

        # Poda por cota optimista: si el máximo posible no mejora la solución actual, cortar
        if _cota_optimista(idx, alcanzados, costo_actual) <= mejor["cobertura"]:
            return

        it = intereses_ord[idx]

        # Rama de INCLUSIÓN: tomar el interés actual si entra en el presupuesto
        if costo_actual + it.costo <= presupuesto_max:
            seleccion.append(it)
            _backtrack(
                idx + 1,
                costo_actual + it.costo,
                alcanzados | usuarios_por_interes[it.id],
                seleccion,
            )
            seleccion.pop()

        # Rama de EXCLUSIÓN: no tomar el interés actual
        _backtrack(idx + 1, costo_actual, alcanzados, seleccion)

    print("\nIntereses disponibles:")
    for i in intereses:
        print(f"  {i.id:02d} - {i.nombre:15s} | Costo: {i.costo}")

    print(f"\n--- Backtracking: Suma de Subconjuntos (presupuesto={presupuesto_max}) ---\n")
    print("Explorando combinaciones...")

    _backtrack(0, 0, set(), [])

    print(f"Llamadas recursivas realizadas : {mejor['llamadas']}")
    print(f"Subconjuntos evaluados (aprox.): 2^{len(intereses)} = {2**len(intereses)} máximo sin podas")

    print("\n--- Selección Óptima encontrada ---")
    for it in sorted(mejor["seleccion"], key=lambda i: i.id):
        n_usuarios_cat = len(usuarios_por_interes[it.id])
        print(f"  {it.id:02d} - {it.nombre:15s} | Costo: {it.costo:3d} | Usuarios en categoría: {n_usuarios_cat}")

    print("\n--- RESULTADO FINAL (Backtracking) ---")
    print(f"Presupuesto máximo : {presupuesto_max}")
    print(f"Presupuesto usado  : {mejor['costo']}")
    print(f"Restante           : {presupuesto_max - mejor['costo']}")
    print(f"Usuarios alcanzados: {mejor['cobertura']} de {total_usuarios}")
    print(f"Cobertura final    : {100 * mejor['cobertura'] / total_usuarios:.2f}%")


if __name__ == "__main__":
    users, intereses = simular_red_social()
    idx = indexar_usuarios_por_interes(users, len(intereses))

    presupuesto = 300
    backtracking_max_cobertura(intereses, idx, presupuesto, len(users))
