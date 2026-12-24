"""Batched mobile chassis control, scheduled before physics by World."""
import math
import torch


def yaw(pose):
    x,y,z,w = pose[...,3:].unbind(-1)
    return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap(angle):
    return torch.atan2(torch.sin(angle),torch.cos(angle))


class ChassisController:
    def __init__(self, robot, scene, *, max_linear=.22, max_angular=.7,
                 min_linear=.035, min_angular=.15,
                 linear_acceleration=.4, angular_acceleration=1.4,
                 position_tolerance=.015, yaw_tolerance=.025, holonomic=False,
                 linear_gain=.8, angular_gain=2., hold_target=True):
        self.robot, self.scene = robot, scene
        self.holonomic = holonomic
        self.hold_target = hold_target
        self.max_linear,self.max_angular = max_linear,max_angular
        self.min_linear,self.min_angular = min_linear,min_angular
        self.linear_acceleration,self.angular_acceleration = linear_acceleration,angular_acceleration
        self.position_tolerance,self.yaw_tolerance = position_tolerance,yaw_tolerance
        self.linear_gain, self.angular_gain = linear_gain, angular_gain
        self.target = self.pose().clone()
        self.command = self.target.new_zeros((len(self.target),3 if holonomic else 2))
        self.has_target = torch.zeros(len(self.target),dtype=torch.bool,device=self.target.device)
        self.single_step_pose = torch.zeros_like(self.has_target)
        self.position_arrived = torch.zeros_like(self.has_target)
        self.twist_active = torch.zeros_like(self.has_target)
        self.twist = torch.zeros_like(self.command)

    def pose(self):
        data = self.robot.native.data
        pose = self.robot._as_tensor(data.root_link_pose_w).clone()
        pose[:,:3] -= self.robot._as_tensor(self.scene.env_origins)
        return pose

    def velocity(self):
        return self.robot._as_tensor(self.robot.native.data.root_link_vel_w)

    def set_target(self,target,mask=None,env_ids=None):
        ids = self.robot._env_ids(env_ids,len(self.target),self.target.device)
        if not isinstance(target,torch.Tensor):
            raise TypeError('chassis target must be a Tensor')
        target = target.to(self.target)
        if target.ndim == 1:
            target = target.expand(len(ids),-1)
        if target.shape != (len(ids),7) or not torch.isfinite(target).all():
            raise ValueError('chassis pose requires finite [env,7]')
        valid = self.robot._mask(mask,tuple(target.shape),target.device)
        if not torch.equal(valid,valid[:,:1].expand_as(valid)):
            raise ValueError('chassis pose mask must select whole poses')
        active = valid[:,0]
        if (not torch.allclose(torch.linalg.vector_norm(target[active,3:],dim=-1),
                               target.new_ones(int(active.sum())),atol=1e-4,rtol=0)
                or bool((target[active,3:5].abs()>1e-4).any())):
            raise ValueError('chassis targets require normalized planar xyzw rotation')
        # z describes the current navigation floor, not a commanded lift.
        if not self.hold_target:
            target = target.clone()
            target[active, 2] = self.pose()[ids[active], 2]
        elif bool((target[active,2]-self.pose()[ids[active],2]).abs().gt(.08).any()):
            raise ValueError('chassis cannot control vertical displacement')
        changed = (self.target[ids[active],:2]-target[active,:2]).abs().amax(dim=1)>1e-6
        self.position_arrived[ids[active][changed]] = False
        self.target[ids[active]] = target[active]
        self.has_target[ids[active]] = True
        self.single_step_pose[ids[active]] = False
        self.twist_active[ids[active]] = False

    def set_twist(self, target, mask=None, env_ids=None):
        """Set body-forward speed and yaw rate for the selected environments."""
        ids = self.robot._env_ids(env_ids, len(self.target), self.target.device)
        target = target.to(self.target)
        if target.ndim == 1:
            target = target.expand(len(ids), -1)
        if target.shape != (len(ids), 2) or not torch.isfinite(target).all():
            raise ValueError("chassis twist requires finite [env,2]")
        valid = self.robot._mask(mask, tuple(target.shape), target.device)
        if not torch.equal(valid, valid[:, :1].expand_as(valid)):
            raise ValueError("chassis twist mask must select the whole command")
        ids, target = ids[valid[:, 0]], target[valid[:, 0]]
        if (bool(target[:, 0].abs().gt(self.max_linear + 1e-6).any())
                or bool(target[:, 1].abs().gt(self.max_angular + 1e-6).any())):
            raise ValueError("chassis twist exceeds this robot's mobility limits")
        # Holonomic pose tracking uses a third, lateral channel, which stays zero in twist mode.
        self.twist[ids, 0] = target[:, 0]
        self.twist[ids, -1] = target[:, 1]
        self.twist_active[ids] = True
        self.has_target[ids] = False
        self.single_step_pose[ids] = False

    def step(self,dt):
        pose = self.pose()
        heading = yaw(pose)
        delta = self.target[:,:2]-pose[:,:2]
        distance = torch.linalg.vector_norm(delta,dim=1)
        bearing = wrap(torch.atan2(delta[:,1],delta[:,0])-heading)
        reverse = bearing.abs()>math.pi/2
        error = torch.where(reverse,wrap(bearing+math.pi),bearing)
        # Stop strictly inside the tool's acceptance region. With identical
        # thresholds, ground-contact jitter repeatedly resets its settle timer.
        # Once position is reached, finish yaw without chasing contact jitter.
        # Re-enter translation only if the base leaves the outer tolerance.
        arrived = torch.where(self.position_arrived,
            distance <= self.position_tolerance, distance <= self.position_tolerance * .5)
        if not self.hold_target:
            # A policy frame bypasses navigation, including its arrival hysteresis.
            arrived = torch.where(self.twist_active.any() & ~self.has_target, self.position_arrived, arrived)
        self.position_arrived = arrived
        goal_heading = yaw(self.target)
        final_turn = wrap(goal_heading - heading)
        use_heading = arrived | self.holonomic
        if not self.hold_target:
            # Keep the approach straight when the residual lateral error is inside the arrival disk.
            lateral = (delta[:, 1] * goal_heading.cos() - delta[:, 0] * goal_heading.sin()).abs()
            use_heading |= (lateral < self.position_tolerance / 3) & (final_turn.abs() <= self.yaw_tolerance)
        angle = torch.where(use_heading, final_turn, error)
        speed = self.linear_gain * distance
        turn = self.angular_gain * angle.abs()
        if self.hold_target:
            # Limit a persistent target to speeds from which the base can still stop.
            speed = torch.minimum(speed, (2 * self.linear_acceleration * distance).sqrt())
            turn = torch.minimum(turn, (2 * self.angular_acceleration * angle.abs()).sqrt())
        speed = speed.clamp(self.min_linear, self.max_linear)
        turn = angle.sign() * turn.clamp(self.min_angular, self.max_angular)
        turn = torch.where(use_heading & (angle.abs() <= self.yaw_tolerance * .5), 0., turn)
        if self.holonomic:
            # Root-local +X forward, +Y left; translation does not require a turn.
            direction = torch.nn.functional.normalize(delta,dim=1)
            linear = torch.where(arrived[:,None],0.,direction*speed[:,None])
            c,s = heading.cos(),heading.sin()
            desired = torch.stack((c*linear[:,0]+s*linear[:,1],
                                   -s*linear[:,0]+c*linear[:,1],turn),1)
            desired = torch.where(self.twist_active[:, None], self.twist, desired)
            change = desired-self.command
            norm = change[:,:2].norm(dim=1,keepdim=True)
            change[:,:2] *= (self.linear_acceleration*dt/norm.clamp_min(1e-8)).clamp_max(1.)
            change[:,2].clamp_(-self.angular_acceleration*dt,self.angular_acceleration*dt)
            self.command += change
        else:
            speed = torch.where(reverse,-speed,speed)
            steering = error if self.hold_target else angle
            speed = torch.where(arrived | (steering.abs() > .35), 0., speed)
            desired = torch.stack((speed,turn),1)
            desired = torch.where(self.twist_active[:, None], self.twist, desired)
            limits = self.command.new_tensor([self.linear_acceleration,self.angular_acceleration])*dt
            self.command += (desired-self.command).clamp(-limits,limits)
        self.command[~(self.has_target | self.twist_active)] = 0
        if self.hold_target:
            # The navigation skill renews its waypoint each control tick.
            self.has_target &= ~self.single_step_pose
        else:
            # Policy velocities are already limited. Consume each command once.
            self.command[self.twist_active] = self.twist[self.twist_active]
            self.has_target.zero_()
            self.twist_active.zero_()
        self.write_velocity(self.command)

    def write_velocity(self,command):
        heading = yaw(self.pose())
        velocity = self.velocity().clone()
        lateral = command[:,1] if self.holonomic else 0.
        velocity[:,0] = command[:,0]*torch.cos(heading)-lateral*torch.sin(heading)
        velocity[:,1] = command[:,0]*torch.sin(heading)+lateral*torch.cos(heading)
        velocity[:,5] = command[:,-1]
        self.robot.native.write_root_link_velocity_to_sim_index(root_velocity=velocity)

    def reset(self,env_ids=None):
        ids = self.robot._env_ids(env_ids,len(self.target),self.target.device)
        self.target[ids] = self.pose()[ids]
        self.command[ids] = 0
        self.has_target[ids] = False
        self.single_step_pose[ids] = False
        self.twist_active[ids] = False
        self.twist[ids] = 0
        self.position_arrived[ids] = False
        # World.reset restores the committed physical velocity. Controller
        # reset clears commands/targets only; it must not overwrite that state.
