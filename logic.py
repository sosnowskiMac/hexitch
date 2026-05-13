from interface import BLUE, WHITE, RED

LEFT = 121
RIGHT = 121 + 1
TOP = 121 + 2
BOTTOM = 121 + 3

def check_win(union_find, player):
    if player == 0:
        return union_find.find(LEFT) == union_find.find(RIGHT)
    else:
        return union_find.find(TOP) == union_find.find(BOTTOM)
    
def check_move_viable(colors, hex_index):
    return colors[hex_index] == WHITE

def get_grid_indexes(size, hex_index):
    return divmod(hex_index, size)

def get_color_neighbors(colors, player, hex_index):
    neighbours = []
    check_color = BLUE if player == 0 else RED
    if colors[hex_index - 11] == check_color:
        neighbours.append(hex_index - 11)
    if colors[hex_index - 10] == check_color:
        neighbours.append(hex_index - 10)
    if colors[hex_index - 1] == check_color:
        neighbours.append(hex_index - 1)
    if colors[hex_index + 1] == check_color:
        neighbours.append(hex_index + 1)
    if colors[hex_index + 9] == check_color:
        neighbours.append(hex_index + 9)
    if colors[hex_index + 10] == check_color:
        neighbours.append(hex_index + 10)
    return neighbours
    

def make_move(union_find, colors, player, hex_index):
    if not check_move_viable(colors, hex_index):
        return False
    colors[hex_index] = BLUE if player == 0 else RED
    if player == 0:
        if hex_index % 11 == 0:
            union_find.union(hex_index, LEFT)
        if hex_index % 11 == 10:
            union_find.union(hex_index, RIGHT)
    else:
        if hex_index < 11:
            union_find.union(hex_index, TOP)
        if hex_index >= 110:
            union_find.union(hex_index, BOTTOM)
    for neighbor in get_color_neighbors(colors, player, hex_index):
        union_find.union(hex_index, neighbor)
    return True