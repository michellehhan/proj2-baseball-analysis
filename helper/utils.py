import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

####################################
# VISUALIZATION: TABLE AND GRAPH
####################################
def calculate_probability(data, verbose = True):
    """ Takes in row of data from baseball reference and calculates probability of each event
    @param: row of data, e.g., redsox_df[redsox_df['Player'] == 'Team Totals']
    @return: dict of normalized probabilities for single, double, triple, homerun, walk, out"""

    if data.empty: # double check data not empty 
        print("Error: Player data not found.")
        return None
    
    ab = data['AB'].values[0] # at bats
    hit = data['H'].values[0] # total hits
    double = data['2B'].values[0] # doubles
    triple = data['3B'].values[0] # triples
    homerun = data['HR'].values[0] # homeruns
    single = hit - (double + triple + homerun) # singles 
    hit_by_pitch = data['HBP'].values[0] # result in walk
    base_on_balls = data['BB'].values[0] # result in walk
    int_base_on_balls = data['IBB'].values[0] # intentional base on balls 
    double_play = data['GIDP'].values[0] # double play

    walk = hit_by_pitch + base_on_balls + int_base_on_balls
    pa = ab + walk # plate appearances
    total_outs = pa - walk - hit + double_play # total outs which includes strikeouts 
    if pa != 0:
        prob = {}
        prob['single'] = single / pa
        prob['double'] = double / pa
        prob['triple'] = triple / pa
        prob['homerun'] = homerun / pa
        prob['walk'] = walk / pa
        prob['out'] = total_outs / pa

        prob_total = sum(prob.values()) # normalizing probabilities 
        prob = {k: v/prob_total for k, v in prob.items()}

        if verbose:
            print("out prob: ", round(prob['out'], 3))
            print("total probabilities after normalization: ", round(sum(prob.values()))) # for sanity check
    else:
        print("Error: Invalid Plate Appearances = 0")
        return None
    
    return prob

####################################
# TABLE PRINTING
####################################
def print_table(values, states=None, state_index_map=None, decimal_places=4):
    """ Print values associated with each state in table form
    @param values: dict or array of values for each state
    @param states: list of states (default: uses global 'states')
    @param state_index_map: dict mapping states to indices (default: uses global 'state_index')
    @param decimal_places: number of decimal places to display"""
    
    # use defaults if not provided
    if states is None:
        import __main__
        states = getattr(__main__, 'states', None)
        if states is None:
            raise ValueError("Must provide 'states' parameter or define global 'states'")
    if state_index_map is None:
        import __main__
        state_index_map = getattr(__main__, 'state_index', None)
        if state_index_map is None:
            raise ValueError("Must provide 'state_index_map' or define global 'state_index'")
    
    # detect format based on first non-absorbing state
    first_state = [s for s in states if s != '3_outs'][0]
    is_two_event = len(first_state) == 2  # (runner_on_second, outs)
    
    data = []
    
    if is_two_event: # two event version: only 2nd base
        for runner_on_second in [0, 1]:
            bases = "000" if runner_on_second == 0 else "010"
            row = [bases]
            for outs in range(3):
                state = (runner_on_second, outs)
                if isinstance(values, dict):
                    value = values.get(state, 0)
                else:
                    value = values[state_index_map[state]]
                row.append(value)
            data.append(row)
    else: # realistic version: track all three bases
        for third in [0, 1]:
            for second in [0, 1]:
                for first in [0, 1]:
                    bases = f"{first}{second}{third}"
                    row = [bases]
                    for outs in range(3):
                        state = (first, second, third, outs)
                        if isinstance(values, dict):
                            value = values.get(state, 0)
                        else:
                            value = values[state_index_map[state]]
                        row.append(value)
                    data.append(row)
    
    table = pd.DataFrame(data, columns=['Bases', '0 Outs', '1 Out', '2 Outs'])
    pd.options.display.float_format = f'{{:.{decimal_places}f}}'.format
    print(table.to_string(index=False))

# visualization function for MC - generalized for both formats
def visualize_mc(title, transition_matrix, states, threshold=0.1):
    """Visualize a Markov chain as a directed graph.
    @param title: plot title
    @param transition_matrix: matrix of transition probabilities
    @param states: list of states (2-event, full-base format, or '3_outs')
    @param threshold: minimum transition probability for drawing an edge for readability"""

    G = nx.DiGraph()
    # detect format based on first non-absorbing state
    first_state = [s for s in states if s != '3_outs'][0]
    is_two_event = len(first_state) == 2  # (runner_on_second, outs)
    
    for i, state in enumerate(states): # add node
        if state == "3_outs":
            label = "3 Outs"
        else:
            if is_two_event:
                # two-event format: (runner_on_second, outs)
                second, outs = state
                bases = "___" if second == 0 else "_2_"
            else:
                # realistic format: (first, second, third, outs)
                first, second, third, outs = state
                bases = "___" if (first, second, third) == (0, 0, 0) else \
                        f"{'1' if first else '_'}{'2' if second else '_'}{'3' if third else '_'}"
            label = f"{bases}\n{outs}out"
        G.add_node(i, label=label)
    
    for i in range(len(states)): # add edge
        for j in range(len(states)):
            prob = transition_matrix[i, j]
            if prob > threshold:
                G.add_edge(i, j, weight=prob)
    
    pos = nx.spring_layout(G, k=2, iterations=50)
    plt.figure(figsize=(8, 6))
    # draw nodes
    labels = nx.get_node_attributes(G, 'label')
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                           node_size=500, alpha=0.9)
    nx.draw_networkx_labels(G, pos, labels, font_size=8)
    # draw edges
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    nx.draw_networkx_edges(G, pos, edge_color=weights, 
                           edge_cmap=plt.cm.viridis, 
                           width=2, alpha=0.6,
                           connectionstyle='arc3,rad=0.1',
                           arrows=True, arrowsize=15)
    edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" 
                   for u, v in edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=6)
    plt.title(title, fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# usage examples:
    # for two-event:
    # visualize_mc("Simplified Two-Event MC", transition_matrix_warmup, states_warmup, threshold=0.1)
    # for realistic:
    # visualize_mc("Full Baseball MC", transition_matrix, states, threshold=0.1)

####################################
# TEAM DRAFTING VALIDATION
####################################
def validate_team(players, player_indices, budget=65):
    """Validates team assignment satisfies all requirements, throws errors if not
    @param: DataFrame players, list player_indices (9 integers), int budget
    @return: list of player names if valid"""

    fielding_positions = ['1B', '2B', '3B', 'SS', 'C', 'LF', 'CF', 'RF']
    if len(player_indices) != 9: # exactly 9 players
        raise ValueError(f"Must select exactly 9 players, got {len(player_indices)}")
    if len(player_indices) != len(set(player_indices)): # cannot select the same player multiple times
        raise ValueError("Cannot select the same player multiple times")
    
    # converting indices into player names 
    player_names = []
    position_counts = {pos: 0 for pos in fielding_positions}
    total_cost = 0
    for idx in player_indices:
        if idx < 0 or idx >= len(players): # invalid index 
            raise ValueError(f"Invalid index: {idx}. Must be 0-{len(players)-1}")
        player_row = players.iloc[idx]
        player_names.append(player_row['Player'])
        pos = player_row['Pos']
        price = player_row['Price']
        total_cost += price
        if pos in fielding_positions:
            position_counts[pos] += 1
    # check if dh filled by dh 
    dh_count = sum(1 for idx in player_indices 
                   if players.iloc[idx]['Pos'] == 'DH') 
    if dh_count == 1:  # dedicated dh
        for pos, count in position_counts.items():
            if count != 1:
                raise ValueError(f"Position {pos} has {count} players, must have exactly 1")
    elif dh_count == 0:  # fielding player as DH
        counts_list = list(position_counts.values())
        if counts_list.count(2) != 1 or counts_list.count(1) != 7:
            raise ValueError(
                "When DH is filled by a fielding player, exactly one position should "
                "have 2 players (one at the position, one as DH), and all others should have 1"
            )
    else:
        raise ValueError(f"Cannot have {dh_count} DH players, must be 0 or 1")
    
    if total_cost > budget: # budget check
        raise ValueError(f"Budget exceeded: ${total_cost:.1f}M > ${budget}M")
    print(f"✓ Team validation passed!")
    print(f"Total cost: ${total_cost:.1f}M / ${budget}M")
    print(f"Remaining budget: ${budget - total_cost:.1f}M\n")
    return player_names

def arrange_lineup(players, player_indices):
    """Arrange players in batting order: highest slugging 3rd, rest by OBP descending
    @param: DataFrame players, list player_indices
    @return: list of reordered player indices"""

    if len(player_indices) < 9: # double check enough people in lineup
        raise ValueError("Lineup must have 9 players to arrange.")
    
    player_stats = [] # get OBP and SLG
    for idx in player_indices:
        player = players.iloc[idx]
        slug = player['SLG']
        obp = player['OBP']
        player_stats.append((idx, slug, obp, player['Player']))
    # find best slugger
    best_slugger = max(player_stats, key=lambda x: x[1])
    
    # sort remaining 8 players by OBP descending
    others = [p for p in player_stats if p[0] != best_slugger[0]]
    others.sort(key=lambda x: x[2], reverse=True) 
    
    # batting order: positions 1-2, then best slugger at 3, then positions 4-9
    batting_order_data = [
        others[0],      # 1st: Best OBP
        others[1],      # 2nd: 2nd best OBP
        best_slugger,   # 3rd: Best slugger
        others[2],      # 4th: 3rd best OBP
        others[3],      # 5th: 4th best OBP
        others[4],      # 6th: 5th best OBP
        others[5],      # 7th: 6th best OBP
        others[6],      # 8th: 7th best OBP
        others[7],      # 9th: 8th best OBP 
    ]
    reordered_indices = [data[0] for data in batting_order_data]
    print("Batting Order (optimized: best slugger 3rd, others by OBP):")
    for i, data in enumerate(batting_order_data, 1):
        idx, slug, obp, name = data
        player = players.iloc[idx]
        print(f"  {i}. {name:25s} ({player['Pos']:3s}) OBP: {obp:.3f}, SLG: {slug:.3f} - ${player['Price']:.1f}M")
    return reordered_indices

def indices_to_lineup(players, player_indices):
    """Convert player indices to lineup format for simulation
    @param: DataFrame players, list player_indices
    @return: list of dicts with player probabilities"""

    lineup = []
    for idx in player_indices:
        player_row = players.iloc[idx:idx+1]
        player_prob = calculate_probability(player_row, verbose=False)
        player_prob['name'] = players.iloc[idx]['Player']
        lineup.append(player_prob)
    return lineup

def submit_team(players, player_indices, budget=65):
    """Complete team submission: validate, arrange, and convert to simulation format
    @param: DataFrame players, list player_indices, int budget
    @return: lineup ready for simulation"""

    print("="*60)
    print("TEAM SUBMISSION")
    print("="*60 + "\n")
    # validate team
    validate_team(players, player_indices, budget) 
    # print team lineup
    print_lineup(players, player_indices)
    # convert to simulation format
    lineup = indices_to_lineup(players, player_indices)
    
    print("\n✓ TEAM READY FOR SIMULATION\n")
    
    return lineup

def print_lineup(players, player_indices):
    """Print batting order with player details
    @param: DataFrame players, list player_indices (in batting order)
    @return: None (just prints)"""
    
    print("Batting Order:")
    print("-" * 70)
    for i, idx in enumerate(player_indices, 1):
        player = players.iloc[idx]
        name = player['Player']
        pos = player['Pos']
        price = player['Price']
        print(f"  {i}. {name:25s} ({pos:3s}) - ${price:.1f}M")
    
    total_cost = players.loc[player_indices, 'Price'].sum()
    print("-" * 70)
    print(f"Total Cost: ${total_cost:.1f}M")
