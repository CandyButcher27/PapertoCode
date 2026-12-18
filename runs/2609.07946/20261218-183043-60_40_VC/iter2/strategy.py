month_key = idx.to_period("M")
is_last_of_month = np.zeros(len(idx), dtype=bool)
for i in range(len(idx) - 1):
    if month_key[i] != month_key[i + 1]:
        is_last_of_month[i] = True
if len(idx) > 0:
    is_last_of_month[-1] = True
