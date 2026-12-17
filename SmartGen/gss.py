from typing import List, Tuple, Dict

class LinkAnalyzer:
    def __init__(self, actions: Dict[str, int]):
        self.actions = actions
        self.number_set = set()
        self.transition_matrix = None
        self.number_to_index = {}
        self.index_to_number = {}
        self.link_counts = {}

        for action, index in actions.items():
            self.index_to_number[index] = action

    def fit_sequences(self, sequences: List[List[int]]):

        for numbers in sequences:
            self.number_set.update(numbers)

        for idx, num in enumerate(sorted(self.number_set)):
            self.number_to_index[num] = idx
            self.link_counts[num] = {}

        for numbers in sequences:
            for i in range(len(numbers) - 1):
                current_num = numbers[i]
                next_num = numbers[i + 1]

                if next_num not in self.link_counts[current_num]:
                    self.link_counts[current_num][next_num] = 0
                self.link_counts[current_num][next_num] += 1

    def get_top_transitions(self, top_n: int = 5) -> Dict[int, List[Tuple[int, int]]]:
        top_transitions = {}
        for num, transitions in self.link_counts.items():
            sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)[:top_n]
            top_transitions[num] = sorted_transitions
        return top_transitions

def build_transition_guidance(sequences: List[List[int]], actions: Dict[str, int]):
    """Pure GSS builder shared by ATM and read-only relation previews."""
    analyzer = LinkAnalyzer(actions)
    analyzer.fit_sequences(sequences)
    top_transitions = analyzer.get_top_transitions(top_n=5)
    transition_results = {}

    for num, transitions in top_transitions.items():
        action_key = str(analyzer.index_to_number[num])

        if not transitions:
            transition_results[action_key] = {
                "message": "It is usually not followed by the next action.",

            }
        else:
            transition_data = []
            for next_num, count in transitions:
                transition_data.append({
                    "next_action": analyzer.index_to_number[next_num],
                    "count": count
                })

            transition_results[action_key] = {
                "message": "The most common action following it",
                "transitions": transition_data
            }

    return transition_results
