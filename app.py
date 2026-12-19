import numpy as np
import pandas as pd
import streamlit as st

from solver import TooManyNodes, branch_and_bound, min_times, reduce_by_time, reduce_dominated, tree_dot

EXAMPLE_C = [[3, 7, 2, 2], [4, 8, 1, 3], [5, 9, 6, 2], [6, 10, 7, 1], [7, 5, 3, 1]]
EXAMPLE_T = [[1.5, 3, 2, 9], [2, 6, 5, 10], [3, 7, 6, 11], [4, 8, 7, 12], [4, 9, 8, 5]]
MAX_TASKS = 10
MAX_NODES = 8

st.set_page_config(page_title="ЛР2 Распределение задач по узлам", layout="wide")
ss = st.session_state


def make_df(data, n, m):
    df = pd.DataFrame(np.nan, index=range(n), columns=range(m), dtype=float)
    src = pd.DataFrame(data).astype(float)
    r, c = min(n, src.shape[0]), min(m, src.shape[1])
    df.iloc[:r, :c] = src.iloc[:r, :c].values
    df.index = [f"Задача {i + 1}" for i in range(n)]
    df.columns = [f"Узел {j + 1}" for j in range(m)]
    return df


def resize():
    ss.C = make_df(ss.C_cur.values, ss.n, ss.m)
    ss.T = make_df(ss.T_cur.values, ss.n, ss.m)
    ss.ver += 1


def apply_variant():
    ss.n, ss.m, ss.tz = 5, 4, 20.0
    c, t = make_df(EXAMPLE_C, 5, 4), make_df(EXAMPLE_T, 5, 4)
    for i in range(5):
        v = (ss.group + ss.brigade + i + 1) / 2
        c.iloc[i, 0] = v
        t.iloc[i, 0] = v
    ss.C, ss.T = c, t
    ss.ver += 1


def clear_all():
    ss.C = make_df([[np.nan]], ss.n, ss.m)
    ss.T = make_df([[np.nan]], ss.n, ss.m)
    ss.ver += 1


def show(matrix, keep=None):
    rows = []
    for i, row in enumerate(matrix):
        rows.append([f"{v:g}" if keep is None or keep[i][j] else "-" for j, v in enumerate(row)])
    df = pd.DataFrame(rows, index=[f"Задача {i + 1}" for i in range(len(matrix))],
                      columns=[f"Узел {j + 1}" for j in range(len(matrix[0]))])
    st.dataframe(df, use_container_width=True)


if "C" not in ss:
    ss.ver = 0
    ss.group, ss.brigade = 3, 1
    apply_variant()

st.title("Распределение задач по узлам управления")

with st.sidebar:
    st.header("Размеры и ограничение")
    st.number_input("Количество задач I", 1, MAX_TASKS, step=1, key="n", on_change=resize)
    st.number_input("Количество узлов J", 1, MAX_NODES, step=1, key="m", on_change=resize)
    st.number_input("Допустимое общее время Tз", min_value=0.0, step=0.5, key="tz")
    st.button("Очистить матрицы", on_click=clear_all, use_container_width=True)
    st.header("Вариант")
    st.number_input("Номер группы", 1, 999, step=1, key="group")
    st.number_input("Номер бригады", 1, 99, step=1, key="brigade")
    st.button("Применить вариант", on_click=apply_variant, use_container_width=True)

cfg = {col: st.column_config.NumberColumn(col, min_value=0.0, max_value=1e6, step=0.1, format="%g")
       for col in ss.C.columns}

left, right = st.columns(2)
with left:
    st.subheader("Матрица затрат C")
    ss.C_cur = st.data_editor(ss.C, column_config=cfg, num_rows="fixed", key=f"c{ss.ver}",
                              use_container_width=True)
with right:
    st.subheader("Матрица времени T")
    ss.T_cur = st.data_editor(ss.T, column_config=cfg, num_rows="fixed", key=f"t{ss.ver}",
                              use_container_width=True)

if not st.button("Рассчитать", type="primary"):
    st.info("Введите данные и нажмите «Рассчитать».")
    st.stop()

errors = []
for name, df in (("C", ss.C_cur), ("T", ss.T_cur)):
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isna().values.any():
        errors.append(f"В матрице {name} есть пустые или нечисловые ячейки.")
    elif (df.values < 0).any():
        errors.append(f"В матрице {name} есть отрицательные значения.")
if ss.tz <= 0:
    errors.append("Допустимое время Tз должно быть больше 0.")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

C = ss.C_cur.astype(float).values.tolist()
T = ss.T_cur.astype(float).values.tolist()
n, m, tz = len(C), len(C[0]), float(ss.tz)

if all(v == 0 for row in T for v in row):
    st.warning("Все элементы матрицы T равны нулю. Проверьте исходные данные.")

st.header("Шаг 1. Исключение заведомо невыгодных элементов")
st.write("В каждой строке находится элемент с минимальными затратами. Вычеркиваются элементы, "
         "у которых и затраты, и время не меньше, чем у него.")
keep0 = reduce_dominated(C, T)
a, b = st.columns(2)
with a:
    st.markdown("**C(0)**")
    show(C, keep0)
with b:
    st.markdown("**T(0)**")
    show(T, keep0)

st.header("Шаг 2. Проверка ограничения по времени")
mins = min_times(T, keep0)
st.dataframe(pd.DataFrame({"Минимальное время решения": [f"{v:g}" for v in mins]},
                          index=[f"Задача {i + 1}" for i in range(n)]).T, use_container_width=True)
st.write(f"Общее время, если каждую задачу решать в самом быстром для нее узле: **{sum(mins):g}**. "
         f"Допустимое общее время Tз = **{tz:g}**.")
if sum(mins) > tz + 1e-9:
    st.error("Даже при минимальном времени решения каждой задачи ограничение Tз нарушается. "
             "Допустимого распределения не существует, расчет остановлен. Увеличьте Tз или измените матрицу T.")
    st.stop()

st.write("Вычеркиваются элементы, для которых сумма минимальных времен остальных задач плюс t_rj больше Tз.")
keep1 = reduce_by_time(T, keep0, tz)
a, b = st.columns(2)
with a:
    st.markdown("**C(1)**")
    show(C, keep1)
with b:
    st.markdown("**T(1)**")
    show(T, keep1)
if any(not any(row) for row in keep1):
    st.error("Для одной из задач не осталось ни одного допустимого узла. Расчет невозможен.")
    st.stop()

st.header("Шаг 3. Метод ветвей и границ")
try:
    best, nodes = branch_and_bound(C, T, keep1, tz)
except TooManyNodes:
    st.error("Дерево решений получилось слишком большим (более 5000 вершин). "
             "Уменьшите размер задачи или измените данные.")
    st.stop()

if best["plan"] is None:
    st.error("Не найдено ни одного распределения, удовлетворяющего ограничению по времени.")
    st.stop()

st.write("В вершинах: слева оценка затрат Vc, справа оценка времени Vt. "
         "Серым выделен путь к оптимальному решению, красным пунктиром - вершины, нарушающие ограничение по времени, "
         "серым пунктиром - вершины, исключенные из ветвления, так как их оценка затрат "
         "не меньше затрат уже найденного решения.")
st.graphviz_chart(tree_dot(nodes, n), use_container_width=True)

with st.expander("Список вершин дерева"):
    st.dataframe(pd.DataFrame([{
        "Вершина": nd["id"],
        "Родитель": "" if nd["parent"] is None else nd["parent"],
        "Задача": nd["task"] or "",
        "Узел": nd["node"] or "",
        "Vc": f'{nd["vc"]:g}',
        "Vt": f'{nd["vt"]:g}',
    } for nd in nodes]), hide_index=True, use_container_width=True)

st.header("Результат")
plan = best["plan"]
st.dataframe(pd.DataFrame({
    "Задача": range(1, n + 1),
    "Узел": plan,
    "Затраты": [f"{C[i][plan[i] - 1]:g}" for i in range(n)],
    "Время": [f"{T[i][plan[i] - 1]:g}" for i in range(n)],
}), hide_index=True, use_container_width=True)
x, y, z = st.columns(3)
x.metric("Общие затраты", f'{best["cost"]:g}')
y.metric("Общее время", f'{best["time"]:g}')
z.metric("Tз", f"{tz:g}")
st.success("Оптимальное распределение (задача - узел): " +
           "; ".join(f"{i + 1} - {plan[i]}" for i in range(n)))
