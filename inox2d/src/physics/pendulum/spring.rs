use std::f32::consts::PI;

use glam::{vec2, Vec2};

use crate::node::components::{PhysicsProps, SpringPendulumCtx};
use crate::physics::{
	pendulum::Pendulum,
	runge_kutta::{IsPhysicsVars, PhysicsState},
	PuppetPhysics, SimplePhysicsProps,
};

/// Variables for Runge-Kutta method.
#[derive(Default)]
pub(crate) struct SpringPendulum {
	pub bob_pos: Vec2,
	pub bob_vel: Vec2,
}

impl IsPhysicsVars<4> for SpringPendulum {
	fn get_f32s(&self) -> [f32; 4] {
		[self.bob_pos.x, self.bob_pos.y, self.bob_vel.x, self.bob_vel.y]
	}

	fn set_f32s(&mut self, f32s: [f32; 4]) {
		[self.bob_pos.x, self.bob_pos.y, self.bob_vel.x, self.bob_vel.y] = f32s;
	}
}

impl Pendulum for SpringPendulumCtx {
	fn is_initialized(&self) -> bool {
		self.initialized
	}

	fn mark_initialized(&mut self) {
		self.initialized = true;
	}

	fn get_bob(&self) -> Vec2 {
		self.state.vars.bob_pos
	}

	fn set_bob(&mut self, bob: Vec2) {
		self.state.vars.bob_pos = bob;
	}

	fn tick(&mut self, props: &SimplePhysicsProps, anchor: Vec2, t: f32, dt: f32) -> Vec2 {
		// Run the spring pendulum simulation
		self.state.tick(&eval, (props.0, &props.1.props), &anchor, t, dt);

		self.state.vars.bob_pos
	}
}

/// Acceleration of bob caused by both
/// - gravity.
/// - damped oscillation of the spring-bob system in the radial direction.
fn eval(
	state: &mut PhysicsState<4, SpringPendulum>,
	&(puppet_physics, props): &(&PuppetPhysics, &PhysicsProps),
	anchor: &Vec2,
	_t: f32,
) {
	state.derivatives.bob_pos = state.vars.bob_vel;

	// These are normalized vs. mass
	let spring_ksqrt = props.frequency * 2. * PI;
	let spring_k = spring_ksqrt.powi(2);

	let g = props.gravity * puppet_physics.pixels_per_meter * puppet_physics.gravity;
	let rest_length = props.length - g / spring_k;

	let off_pos = state.vars.bob_pos - *anchor;
	let off_pos_norm = off_pos.normalize_or(Vec2::Y);

	let length_ratio = g / props.length;
	let crit_damp_angle = 2. * length_ratio.sqrt();
	let crit_damp_length = 2. * spring_ksqrt;

	let dist = anchor.distance(state.vars.bob_pos).abs();
	let force = vec2(0., g) - (off_pos_norm * (dist - rest_length) * spring_k);

	let d_bob = state.vars.bob_vel;
	let d_bob_rot = vec2(
		d_bob.x * off_pos_norm.y + d_bob.y * off_pos_norm.x,
		d_bob.y * off_pos_norm.y - d_bob.x * off_pos_norm.x,
	);

	let dd_bob_rot = -vec2(
		d_bob_rot.x * props.angle_damping * crit_damp_angle,
		d_bob_rot.y * props.length_damping * crit_damp_length,
	);

	let dd_bob_damping = vec2(
		dd_bob_rot.x * off_pos_norm.y - dd_bob_rot.y * off_pos_norm.x,
		dd_bob_rot.y * off_pos_norm.y + dd_bob_rot.x * off_pos_norm.x,
	);

	let dd_bob = force + dd_bob_damping;

	state.derivatives.bob_vel = dd_bob;
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::node::components::{PhysicsModel, PhysicsParamMapMode, SimplePhysics, TransformStore};
	use crate::params::ParamUuid;
	use crate::physics::SimplePhysicsCtx;
	use glam::Mat4;

	#[test]
	fn spring_pendulum_damps_stably_and_inits_at_rest() {
		let puppet_phys = PuppetPhysics { pixels_per_meter: 1000.0, gravity: 9.8 };
		let sp = SimplePhysics {
			param: ParamUuid(1),
			model_type: PhysicsModel::SpringPendulum,
			map_mode: PhysicsParamMapMode::XY,
			props: PhysicsProps {
				gravity: 1.0,
				length: 100.0,
				frequency: 2.0,
				angle_damping: 0.7,
				length_damping: 0.7,
				output_scale: Vec2::ONE,
			},
			local_only: false,
		};
		let props = (&puppet_phys, &sp);
		let mut ctx = SpringPendulumCtx::default();
		let anchor = vec2(120.0, -240.0);
		let mut tr = TransformStore::default();
		tr.absolute = Mat4::from_translation(anchor.extend(0.0));

		// First tick initializes bob at rest below anchor -> ~0 output, finite.
		SimplePhysicsCtx::tick(&mut ctx, &props, &anchor, 0.0, 0.01);
		let out0 = ctx.calc_output(&props, &tr, anchor);
		assert!(out0.is_finite() && out0.length() < 0.05, "unexpected rest output: {out0:?}");

		// Displace bob off-axis and verify damping decays velocity rather than exploding.
		ctx.state.vars.bob_pos = anchor + vec2(60.0, 80.0);
		for i in 0..150 {
			SimplePhysicsCtx::tick(&mut ctx, &props, &anchor, i as f32 * 0.01, 0.01);
		}
		assert!(ctx.state.vars.bob_pos.is_finite());
		assert!(ctx.state.vars.bob_vel.length() < 40.0, "damping failed: vel={:?}", ctx.state.vars.bob_vel);
	}
}
