# ממן 11
#שם: חני לרר
#ת.ז: 324143957


import sys
import numpy as np
from collections import deque
from queue import PriorityQueue

# מצב המטרה כלוח
GOAL_STATE_ARRAY = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype='uint8').reshape((3, 3))

# טבלת עזר קבועה: עבור כל אריח, איפה הוא צריך להיות
# (מחשבים פעם אחת כדי לחסוך זמן ריצה)
GOAL_POSITIONS = {
    1: (0, 1), 2: (0, 2),
    3: (1, 0), 4: (1, 1), 5: (1, 2),
    6: (2, 0), 7: (2, 1), 8: (2, 2),
    0: (0, 0)
}


# ---------------------------------------------------
# קלאס PuzzleState
# ---------------------------------------------------

class PuzzleState:
    """
    מייצג מצב בודד של הפאזל.
    מכיל את הלוח, יודע מהלכים חוקיים, ויודע לבצע מהלך.
    """

    def __init__(self, board_array):
        self.board = board_array
        self.rows = 3
        self.cols = 3
        # מציאת המיקום של ה-0 (הריק) נשמרת לטובת יעילות
        coords = np.where(self.board == 0)
        self.blank_row = coords[0][0]
        self.blank_col = coords[1][0]

    def is_goal(self):
        """
        מחזיר True אם הלוח הנוכחי הוא מצב המטרה.
        """
        return np.array_equal(self.board, GOAL_STATE_ARRAY)

    def get_valid_moves(self):

        moves = []
        # בדוק אריח משמאל לריק
        if self.blank_col > 0:
            moves.append(self.board[self.blank_row, self.blank_col - 1])
        # בדוק אריח מימין לריק
        if self.blank_col < self.cols - 1:
            moves.append(self.board[self.blank_row, self.blank_col + 1])
        # בדוק אריח מעל הריק
        if self.blank_row > 0:
            moves.append(self.board[self.blank_row - 1, self.blank_col])
        # בדוק אריח מתחת לריק
        if self.blank_row < self.rows - 1:
            moves.append(self.board[self.blank_row + 1, self.blank_col])
        return moves

    def apply_move(self, tile_to_move):
        """
        מקבל מספר אריח, מבצע את המהלך, ומחזיר PuzzleState .
        """
        # מצא את מיקום האריח שאותו מזיזים
        coords = np.where(self.board == tile_to_move)
        tile_row, tile_col = coords[0][0], coords[1][0]

        # צור עותק חדש של הלוח
        new_board = self.board.copy()

        # בצע את ההחלפה על הלוח החדש
        new_board[self.blank_row, self.blank_col] = tile_to_move  # שים את האריח במקום הריק
        new_board[tile_row, tile_col] = 0  # שים את הריק במקום האריח

        # החזר אובייקט מצב חדש
        return PuzzleState(new_board)


# ---------------------------------------------------
# קלאס SearchNode
# ---------------------------------------------------
class SearchNode:
    """
    אובייקט עזר לאלגוריתמי החיפוש.
    עוטף את ה-state ומוסיף מידע על החיפוש (הורה, עלות וכו')
    """

    def __init__(self, state, parent, action, g_cost):
        self.state = state  # PuzzleState
        self.parent = parent  # SearchNode קודם
        self.action = action  # איזה אריח הוזז כדי להגיע לפה
        self.g_cost = g_cost  # g(n) - העלות האמיתית מההתחלה


# ---------------------------------------------------
# פונקציית reconstruct_path
# ---------------------------------------------------
def reconstruct_path(goal_node):
    """
    מקבל את צומת המטרה ו"הולך אחורה" דרך ההורים
    כדי לבנות את רשימת המהלכים מההתחלה.
    """
    path = []
    current = goal_node
    while current.parent is not None:
        path.append(current.action)
        current = current.parent
    # המסלול כרגע מהסוף להתחלה, אז נהפוך אותו
    return path[::-1]


# ---------------------------------------------------
# אלגוריתם החיפוש BFS
# ---------------------------------------------------
def bfs_search(initial_state):
    """
    אלגוריתם BFS
    """
    if initial_state.is_goal():
        return [], 0, 0

    start_node = SearchNode(state=initial_state, parent=None, action=None, g_cost=0)
    frontier = deque([start_node])
    visited = {initial_state.board.tobytes()}
    expanded_count = 0

    while frontier:
        current_node = frontier.popleft()
        expanded_count += 1  # נספר כצומת שפותח

        for move in current_node.state.get_valid_moves():
            new_state = current_node.state.apply_move(move)

            if new_state.is_goal():
                goal_node = SearchNode(new_state, current_node, move, current_node.g_cost + 1)
                path = reconstruct_path(goal_node)
                return path, len(path), expanded_count  # מחזירים את הספירה הנוכחית

            new_state_key = new_state.board.tobytes()
            if new_state_key not in visited:
                visited.add(new_state_key)
                new_node = SearchNode(new_state, current_node, move, current_node.g_cost + 1)
                frontier.append(new_node)

    return None, 0, expanded_count


# ---------------------------------------------------
# יוריסטיקת Linear Conflicts
# ---------------------------------------------------
def h_linear_conflicts(state):
    """
    יוריסטיקה זו היא סכום של שני דברים:
    1. מרחק מנהטן (Manhattan Distance).
    2. קונפליקטים ליניאריים (כפול 2).
    """
    board = state.board
    total_distance = 0

    # --- חלק 1: חישוב מרחק מנהטן ---
    for r in range(3):
        for c in range(3):
            tile = board[r, c]
            if tile == 0:
                continue
            # מצא איפה האריח אמור להיות
            goal_r, goal_c = GOAL_POSITIONS[tile]
            # הוסף את מרחק מנהטן שלו
            total_distance += abs(r - goal_r) + abs(c - goal_c)

    # --- חלק 2: חישוב קונפליקטים ליניאריים ---

    # בדיקת שורות
    for r in range(3):
        tiles_in_row = []
        for c in range(3):
            tile = board[r, c]
            # בדוק רק אריחים ששייכים לשורה הזו
            if tile != 0 and GOAL_POSITIONS[tile][0] == r:
                tiles_in_row.append((tile, c))  # שמור (מספר, עמודה)

        # בדוק אם יש קונפליקטים בין האריחים שמצאנו
        for i in range(len(tiles_in_row)):
            for j in range(i + 1, len(tiles_in_row)):
                tile_i, col_i = tiles_in_row[i]
                tile_j, col_j = tiles_in_row[j]

                # אם אריח i צריך להיות *אחרי* אריח j, אבל הוא *לפניו*
                if GOAL_POSITIONS[tile_i][1] > GOAL_POSITIONS[tile_j][1]:
                    total_distance += 2  # הוסף קנס

    # בדיקת עמודות (אותו דבר, רק הפוך)
    for c in range(3):
        tiles_in_col = []
        for r in range(3):
            tile = board[r, c]
            # בדוק רק אריחים ששייכים לעמודה הזו
            if tile != 0 and GOAL_POSITIONS[tile][1] == c:
                tiles_in_col.append((tile, r))  # שמור (מספר, שורה)

        # בדוק אם יש קונפליקטים בין האריחים שמצאנו
        for i in range(len(tiles_in_col)):
            for j in range(i + 1, len(tiles_in_col)):
                tile_i, row_i = tiles_in_col[i]
                tile_j, row_j = tiles_in_col[j]

                # אם אריח i צריך להיות *אחרי* אריח j, אבל הוא *לפניו*
                if GOAL_POSITIONS[tile_i][0] > GOAL_POSITIONS[tile_j][0]:
                    total_distance += 2  # הוסף קנס

    return total_distance


# ---------------------------------------------------
# אלגוריתם החיפוש A*
# ---------------------------------------------------
def a_star_search(initial_state, heuristic_func):
    """
    אלגוריתם A* גנרי.
    מקבל פונקציית יוריסטיקה לשימוש.
    """
    if initial_state.is_goal():
        return [], 0, 0

    start_node = SearchNode(state=initial_state, parent=None, action=None, g_cost=0)
    frontier = PriorityQueue()
    tie_breaker = 0  # שובר שוויון עבור תור העדיפויות

    h_cost = heuristic_func(start_node.state)
    f_cost = start_node.g_cost + h_cost
    frontier.put((f_cost, tie_breaker, start_node))

    # ב-A* נשמור ב-visited גם את העלות, למקרה שנמצא
    # מסלול *קצר יותר* לאותו מצב.
    visited = {initial_state.board.tobytes(): start_node.g_cost}

    expanded_count = 0

    while not frontier.empty():
        f_cost_popped, _, current_node = frontier.get()

        # אם הוצאנו מהתור, זה נחשב expanded
        expanded_count += 1

        # ב-A* תקין, הבדיקה קורית בהוצאה
        if current_node.state.is_goal():
            path = reconstruct_path(current_node)
            return path, len(path), expanded_count

        for move in current_node.state.get_valid_moves():
            new_state = current_node.state.apply_move(move)
            new_state_key = new_state.board.tobytes()
            new_g_cost = current_node.g_cost + 1

            # אם לא ביקרנו במצב, או שמצאנו מסלול *טוב יותר*
            if new_state_key not in visited or new_g_cost < visited[new_state_key]:
                visited[new_state_key] = new_g_cost

                h_cost = heuristic_func(new_state)
                f_cost = new_g_cost + h_cost

                new_node = SearchNode(new_state, current_node, move, new_g_cost)

                tie_breaker += 1
                frontier.put((f_cost, tie_breaker, new_node))

    return None, 0, expanded_count


# ---------------------------------------------------
# פונקציית print_solution
# ---------------------------------------------------
def print_solution(algo_name, path, length, expanded):
    """
    מדפיסה פתרון בפורמט הנדרש
    """
    print(f"Algorithm: {algo_name}")
    if path is not None:
        path_str = " ".join(map(str, path))
        print(f"Path: {path_str}")
        print(f"Length: {length}")
    else:
        print("Path: No solution found")
        print("Length: 0")
    print(f"Expanded: {expanded}")
    print("---")


# ---------------------------------------------------
# פונקציית main
# ---------------------------------------------------
def main():
    if len(sys.argv) != 10:
        print("שגיאה: יש לספק בדיוק 9 מספרים עבור הלוח.")
        return

    raw_input_numbers = sys.argv[1:]

    try:
        puzzle_numbers = [int(n) for n in raw_input_numbers]
        initial_array = np.array(puzzle_numbers, dtype='uint8').reshape((3, 3))

        start_state = PuzzleState(initial_array)


        # 1. הרץ את BFS
        bfs_path, bfs_length, bfs_expanded = bfs_search(start_state)
        print_solution("BFS", bfs_path, bfs_length, bfs_expanded)

        # 2. הרץ את A* עם היוריסטיקה
        a_star_lc_path, a_star_lc_length, a_star_lc_expanded = a_star_search(
            start_state,
            h_linear_conflicts
        )
        print_solution("A* (Linear Conflicts)", a_star_lc_path, a_star_lc_length, a_star_lc_expanded)

    except Exception as e:
        print(f"אירעה שגיאה כללית: {e}")


if __name__ == "__main__":
    main()