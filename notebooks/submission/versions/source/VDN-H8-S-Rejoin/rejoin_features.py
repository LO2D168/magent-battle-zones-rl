def rejoin_features(self, grid, own_hp, exposure):
    center = 6 * 13 + 6
    live = grid[:, center:center + 1, 1] > 0
    ally = grid[..., 1] > 0
    green = (grid[..., 6] > 0) & (grid[..., 5] == 0)
    open_green = green & self.visible & (grid[..., 0] == 0) & (grid[..., 3] == 0)
    open_green = open_green & ~(ally & self.nonself)

    ready_hp = 0.8 - 0.0005
    injured = own_hp < ready_hp
    need = ((0.8 - own_hp) / 0.8).clamp(0, 1) * injured * live
    can_recover = open_green.index_select(1, self.target_index[:len(MOVE_OFFSETS)])
    local_space = open_green.to(grid.dtype) @ self.recovery_neighborhood
    recovery = need * can_recover * (1 - exposure)

    ready = ally & self.visible & self.nonself & ~green & (grid[..., 2] >= ready_hp)
    recovery_context = live & (injured | green[:, center:center + 1])
    has_anchor = recovery_context & ready.any(1, keepdim=True)
    distance = torch.where(ready[:, None, :], self.landing_distance, 1.0).amin(2)
    proximity = has_anchor * (1 - distance)
    progress = has_anchor * (distance[:, STAY_ACTION:STAY_ACTION + 1] - distance)
    return torch.stack((recovery, need * local_space, has_anchor.expand_as(distance).to(grid.dtype),
                        proximity, progress), dim=2).index_select(1, self.landing)
