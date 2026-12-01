"""Additional future-job acceptance: frozen module modes, hooks and forwards."""
from baseline_quality_cost import common as c
from baseline_quality_cost.runtime import Job as BaseJob

def structure(models):
    return [(id(module),dict(module._forward_hooks),dict(module._forward_pre_hooks),dict(module._backward_hooks),
             module.__dict__.get('forward')) for model in models for module in model.modules()]

class Job(BaseJob):
    def capture_structure(self):self.initial_structure=structure(self.models)
    def load_models(self):
        result=super().load_models();self.capture_structure();return result
    def proof(self):
        result=super().proof()
        if hasattr(self,'initial_structure'):
            c.require(structure(self.models)==self.initial_structure,'Frozen model module hooks/forwards/registrations changed')
            c.require(all(not module.training for model in self.models for module in model.modules()) and
                all(not p.requires_grad for model in self.models for p in model.parameters()),'Frozen model mode/gradient setting changed')
            result.update(model_hooks_forwards_and_registrations_restored=True,models_frozen_and_eval=True)
        return result
