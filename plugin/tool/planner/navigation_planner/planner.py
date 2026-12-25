"""Static point-cloud A* planner. Execution remains in the navigation tool."""
from dataclasses import dataclass
from collections import OrderedDict
from threading import RLock
import heapq
import math
import torch
from roboevolve.plugin.plugin_manager import BaseTool, ToolSpec
from plugin.common.batch import selected_env_ids
from plugin.tool.planner.common.results import BatchPlanResult, PlanningFailure
from plugin.tool.planner.common.collision import CollisionReader


@dataclass(frozen=True)
class NavigationPlan:
    env_id: int
    path: torch.Tensor  # [K,7] env-local xyzw poses
    collision_key: tuple | None


class NavigationMap:
    def __init__(self, cloud, *, bounds=(-3.,-3.,3.,3.), resolution=.05,
                 radius=.45, margin=.05, z_min=.08, z_max=2.):
        if (len(bounds) != 4 or not all(math.isfinite(x) for x in bounds)
                or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]
                or not all(math.isfinite(v) and v > 0 for v in (resolution,radius))
                or not math.isfinite(margin) or margin < 0
                or not math.isfinite(z_min) or (z_max is not None and (not math.isfinite(z_max) or z_max <= z_min))):
            raise ValueError('invalid navigation map bounds, footprint or height range')
        self.bounds, self.resolution = tuple(bounds), resolution
        self.width, self.height = [math.floor((bounds[i+2]-bounds[i])/resolution) for i in range(2)]
        if min(self.width,self.height) < 1 or self.width*self.height > 1_000_000:
            raise ValueError('navigation grid must contain 1..1000000 cells')
        clearance = radius + margin + resolution / math.sqrt(2)
        xs = bounds[0] + (torch.arange(self.width)+.5)*resolution
        ys = bounds[1] + (torch.arange(self.height)+.5)*resolution
        y,x = torch.meshgrid(ys,xs,indexing='ij')
        blocked = ((x < bounds[0]+clearance) | (x > bounds[2]-clearance)
                   | (y < bounds[1]+clearance) | (y > bounds[3]-clearance))
        if cloud is not None:
            half = cloud.resolution/2
            points = cloud.points.detach().cpu()
            valid = points[:,2]+half > z_min
            if z_max is not None:
                valid &= points[:,2]-half < z_max
            points = torch.unique(points[valid,:2],dim=0)
            # Work only on the grid neighbourhood touched by each voxel.
            for px,py in points.tolist():
                reach = clearance+half
                a = max(0, math.floor((px-reach-bounds[0])/resolution))
                b = min(self.width, math.ceil((px+reach-bounds[0])/resolution)+1)
                c = max(0, math.floor((py-reach-bounds[1])/resolution))
                d = min(self.height, math.ceil((py+reach-bounds[1])/resolution)+1)
                if a >= b or c >= d:
                    continue
                dx = (x[c:d,a:b]-px).abs().sub(half).clamp_min(0)
                dy = (y[c:d,a:b]-py).abs().sub(half).clamp_min(0)
                blocked[c:d,a:b] |= dx.square()+dy.square() <= clearance**2
        self.blocked = blocked.numpy()

    def cell(self, xy):
        return (math.floor((float(xy[1])-self.bounds[1])/self.resolution),
                math.floor((float(xy[0])-self.bounds[0])/self.resolution))

    def free(self, cell):
        y,x = cell
        return 0 <= x < self.width and 0 <= y < self.height and not self.blocked[y,x]

    def segment_free(self, a, b):
        count = max(1, math.ceil(math.dist(a,b)/(self.resolution*.25)))
        return all(self.free(self.cell([a[j]+(b[j]-a[j])*i/count for j in range(2)])) for i in range(count+1))

    def plan(self, start, goal):
        source,target = self.cell(start),self.cell(goal)
        if not self.free(source) or not self.free(target):
            raise ValueError('navigation start or goal lies in occupied space or outside bounds')
        if self.segment_free(start,goal):
            return [start,goal]
        queue, costs, parents = [(0.,0.,source)], {source:0.}, {}
        while queue:
            _,cost,current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if current == target:
                break
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
                nxt = current[0]+dy,current[1]+dx
                if not self.free(nxt) or (dx and dy and (not self.free((current[0],nxt[1])) or not self.free((nxt[0],current[1])))):
                    continue
                nc = cost+math.hypot(dx,dy)
                if nc >= costs.get(nxt,math.inf):
                    continue
                costs[nxt],parents[nxt] = nc,current
                heapq.heappush(queue,(nc+math.dist(nxt,target),nc,nxt))
        else:
            raise ValueError('no collision-free navigation path')
        cells = [target]
        while cells[-1] != source:
            cells.append(parents[cells[-1]])
        points = [start]+[[self.bounds[0]+(x+.5)*self.resolution,self.bounds[1]+(y+.5)*self.resolution]
                          for y,x in reversed(cells)]+[goal]
        path,index = [start],0
        while index < len(points)-1:
            nxt = len(points)-1
            while nxt > index+1 and not self.segment_free(points[index],points[nxt]):
                nxt -= 1
            path.append(points[nxt]); index = nxt
        return path


class NavigationPlanner(BaseTool):
    def __init__(self, *, collision_reader=None):
        super().__init__(ToolSpec('navigation_planner', description='Plan chassis poses against background collision'))
        self.collision_reader = collision_reader or CollisionReader()
        self._owns_collision_reader = collision_reader is None
        self._maps = OrderedDict()
        self._lock = RLock()
        self._closed = False

    def __call__(self, observation, args):
        return self.plan(observation, args)

    def plan(self, observation, args):
        with self._lock:
            if self._closed:
                raise RuntimeError('NavigationPlanner is closed')
            return self._plan(observation, args)

    def _plan(self, observation, args):
        envs = selected_env_ids(args)
        start,target = args['start_pose'],args['target_pose']
        if (not isinstance(start,torch.Tensor) or not isinstance(target,torch.Tensor)
                or start.shape != (len(envs),7) or target.shape != start.shape
                or start.dtype != target.dtype or start.device != target.device
                or not torch.isfinite(start).all() or not torch.isfinite(target).all()):
            raise ValueError('navigation poses require aligned finite Tensor [N,7]')
        if (not torch.allclose(torch.linalg.vector_norm(target[:,3:],dim=1),target.new_ones(len(envs)),atol=1e-4,rtol=0)
                or bool((target[:,3:5].abs()>1e-4).any())
                or bool((target[:,2]-start[:,2]).abs().gt(.08).any())):
            raise ValueError('navigation targets require normalized planar poses on the current floor')
        value = self.collision_reader.read(observation,envs)
        key,cloud = (None,None) if value is None else value
        options = dict(args.get('options',{}))
        signature = (key,repr(sorted(options.items())))
        if signature not in self._maps:
            self._maps[signature] = NavigationMap(cloud,**options)
            while len(self._maps)>8:
                self._maps.popitem(last=False)
        self._maps.move_to_end(signature)
        nav = self._maps[signature]
        results = []
        for row,env in enumerate(envs):
            try:
                xy = nav.plan(start[row,:2].tolist(),target[row,:2].tolist())
                path = target[row].expand(len(xy)-1,-1).clone()
                path[:,2] = start[row,2]
                path[:,:2] = target.new_tensor(xy[1:])
                for i in range(0 if args.get('holonomic',False) else len(path)-1):
                    delta = path[i+1,:2]-path[i,:2]
                    yaw = torch.atan2(delta[1],delta[0])
                    path[i,3:] = target.new_tensor([0.,0.,torch.sin(yaw/2),torch.cos(yaw/2)])
                results.append(NavigationPlan(env,path,key))
            except ValueError as exc:
                results.append(PlanningFailure(({'env_id':env,'status':'navigation_failed','error':str(exc)},)))
        return BatchPlanResult(tuple(results))

    def close(self):
        with self._lock:
            self._closed = True
            self._maps.clear()
            if self._owns_collision_reader:
                self.collision_reader.clear()
