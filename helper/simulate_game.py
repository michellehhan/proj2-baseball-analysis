import random
import math

REQUIRED = {'name','single','double','triple','homerun','walk','out'}

def simulate_game(lineup, max_innings = 9, max_pa = 50, print_play = False):
    """ @param: list of dict lineup where each dict contains player normalized probabilities for event 
                    in the format: [{'name': 'Player Name', 'single': 0.15, 'double': 0.05, ...}, ...]
                    assuming the order in the list is the lineup
                int max_innings the number of innings played
                bool print_play print play by play progress if true
        @return: int final score of the game, i.e. how many runs scored """
    total_score = 0
    lineup_position = 0  # tracks which batter is up (0-8)
    # dictionary key check
    for i, b in enumerate(lineup):
        missing = REQUIRED - set(b.keys())
        if missing:
            raise ValueError(f"Lineup[{i}] missing keys: {sorted(missing)}")
    # valid probability check
    for b in lineup:
        _validate_or_fix_probs(b)
    if print_play:
        print("=" * 60)
        print("GAME START")
        print("=" * 60)
    
    for inning in range(1, max_innings + 1):
        if print_play:
            print(f"Inning {inning}")
        
        first, second, third = False, False, False
        outs = 0
        inning_runs = 0
        pa_count = 0
        while outs < 3:
            # get batter 
            pa_count += 1
            # sanity check
            if pa_count > max_pa:
                raise RuntimeError(f"Safety stop: >50 {max_pa} in a single inning (check probabilities).")
            batter = lineup[lineup_position] 
            batter_name = batter['name'] 
            if print_play:
                bases_desc = get_bases_description(first, second, third)
                print(f"{batter_name} batting. {bases_desc}, {outs} out(s)")
            # simulate pa action 
            event, event_name = simulate_at_bat(batter) 
            if print_play:
                print(f"--> {event_name}!")
            # update game
            first, second, third, outs, runs = update_game_state(
                first, second, third, outs, event
            )
            inning_runs += runs
            # update run if scored 
            if runs > 0 and print_play:
                print(f"  → {runs} run(s) score!")
            # move to next batter
            if not lineup:
                raise ValueError("lineup must contain at least one batter")
            lineup_position = (lineup_position + 1) % len(lineup)

        # compute final score 
        total_score += inning_runs
        if print_play:
            print(f"End of inning {inning}: {inning_runs} run(s) scored")
            print(f"Total score: {total_score}")
            print(f"{'-'*60}")
    if print_play:
        print(f"Final Score: {total_score} runs")
        print("=" * 60)
    
    return total_score

# simulate one plate appearance
def simulate_at_bat(batter):
    events = ['single','double','triple','homerun','walk','out']
    probs  = [batter.get(k, 0.0) for k in events]
    event = random.choices(events, probs, k=1)[0]
    pretty = {
        'single':'Single', 'double':'Double', 'triple':'Triple',
        'homerun':'Homerun', 'walk':'Walk', 'out':'Out'
    }
    return event, pretty[event]

def update_game_state(first, second, third, outs, event):
    bases = [first, second, third]
    runs = 0
    new_outs = outs
    if event == 'single':
        runs += bases[2]
        bases = [True, bases[0], bases[1]]
    elif event == 'double':
        runs += bases[2] + bases[1]
        bases = [False, True, bases[0]]
    elif event == 'triple':
        runs += sum(bases)
        bases = [False, False, True]
    elif event == 'homerun':
        runs += sum(bases) + 1
        bases = [False, False, False]
    elif event == 'walk':
        if bases[2] and bases[1] and bases[0]:
            runs += 1 # runner from 3rd scores
        if bases[1] and bases[0]:
            bases[2] = bases[1] # runner from 2nd moves to 3rd
        if bases[0]:
            bases[1] = bases[0] # runner from 1st moves to 2nd
        bases[0] = True # batter to 1st
    elif event == 'out':
        new_outs += 1
    else: # unknown event
        raise ValueError(f"Unknown event: {event}")

    return bases[0], bases[1], bases[2], new_outs, runs

def get_bases_description(first, second, third):
    if not any([first, second, third]):
        return "Bases empty"
    bases = []
    if first: 
        bases.append("1st")
    if second: 
        bases.append("2nd")
    if third:
        bases.append("3rd")
    if len(bases) == 3:
        return "Bases loaded"
    else:
        return f"Runner(s) on {', '.join(bases)}"

def _validate_or_fix_probs(b):
    keys = ['single','double','triple','homerun','walk','out']
    non_out = ['single','double','triple','homerun','walk']
    s_non_out = sum(b.get(k, 0.0) for k in non_out)
    if 'out' not in b:
        if s_non_out <= 1.0:
            b['out'] = 1.0 - s_non_out
        else:
            # normalize non-out to sum 1 and set out=0
            for k in non_out:
                b[k] = b.get(k,0.0) / s_non_out
            b['out'] = 0.0
    total = s_non_out + b.get('out', 0.0)
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        # strict option: raise
        raise ValueError(f"Probabilities for {b.get('name','<unknown>')} "
                         f"must sum to 1.0 (got {total:.6f})")

def _state(first, second, third): return [first, second, third]

if __name__ == '__main__':
    # Walk cases
    assert update_game_state(1,0,1,0,'walk')[0:4] == (1,1,1,0)  # no run
    assert update_game_state(1,1,1,0,'walk')[0:5] == (1,1,1,0,1)  # run scores

    # Hits
    assert update_game_state(0,0,0,0,'single')[0:4] == (1,0,0,0)
    assert update_game_state(1,1,1,0,'double')[0:5] == (0,1,1,0,2)  # two score, first→third
    assert update_game_state(1,0,0,0,'triple')[0:5] == (0,0,1,0,1)
    assert update_game_state(1,1,0,0,'homerun')[0:5] == (0,0,0,0,3)
    
    print("All tests passed!")
