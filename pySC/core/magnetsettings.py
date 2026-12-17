from typing import Dict, Optional, TYPE_CHECKING
from pydantic import BaseModel, Field, model_validator, PrivateAttr
from .magnet import Magnet, ControlMagnetLink, MAGNET_NAME_TYPE
from .control import Control, LinearConv, IndivControl, KnobControl, SeriesControl

if TYPE_CHECKING:
    from .simulated_commissioning import SimulatedCommissioning

class MagnetSettings(BaseModel, extra="forbid"):
    magnets: Dict[MAGNET_NAME_TYPE, Magnet] = Field(default_factory=dict)
    controls: Dict[str, Control] = Field(default_factory=dict)
    links: Dict[str, ControlMagnetLink] = Field(default_factory=dict)
    index_mapping: Dict[int, MAGNET_NAME_TYPE] = Field(default_factory=dict)
    _parent: Optional["SimulatedCommissioning"] = PrivateAttr(default=None)

    @model_validator(mode="after")
    def check_links_references(self):
        magnet_names = set(self.magnets.keys())
        control_names = set(self.controls.keys())

        for link_key, link in self.links.items():
            if link.magnet_name not in magnet_names:
                raise ValueError(
                    f"Link '{link_key}' references unknown magnet '{link.magnet_name}'"
                )
            if link.control_name not in control_names:
                raise ValueError(
                    f"Link '{link_key}' references unknown control '{link.control_name}'"
                )

        for magnet in self.magnets.values():
            magnet._parent = self  # Set the parent to the current settings instance
        self.connect_links()
        return self

    def add_magnet(self, magnet: Magnet) -> None:
        if magnet.name in self.magnets:
            raise ValueError(f"Magnet '{magnet.name}' already exists")
        self.magnets[magnet.name] = magnet
        self.index_mapping[magnet.sim_index] = magnet.name

    def add_control(self, control: Control) -> None:

        ## TODO allow to change name if it is already used

        if control.name in self.controls:
            raise ValueError(f"Control '{control.name}' already exists")
        self.controls[control.name] = control

    def add_link(self, link: ControlMagnetLink) -> None:
        """Add a link between a control and a magnet."""
        if link.magnet_name not in self.magnets:
            raise ValueError(f"Magnet '{link.magnet_name}' not found")
        if link.control_name not in self.controls:
            raise ValueError(f"Control '{link.control_name}' not found")

        required_max_order = link.order - 1

        magnet = self.magnets[link.magnet_name]
        magnet.ensure_max_order(required_max_order=required_max_order)
        self.links[link.link_name] = link

    def validate_one_component(self, component: str, magnet_name: Optional[MAGNET_NAME_TYPE] = None) -> tuple[str, int]:
        if component[0] not in ["A", "B"]:
            raise ValueError(
                f"Invalid component '{component}' for magnet '{magnet_name}', must start with 'A' or 'B'"
            )
        if component[-1] == 'L':
            digit_str = component[1:-1]
        else:
            digit_str = component[1:]

        if not digit_str.isdigit():
            raise ValueError(
                f"Invalid component '{component}' for magnet '{magnet_name}', must be in the form 'A1', 'B2', etc."
            )
        order = int(digit_str) - 1  # Extract the order part
        if order < 0:
            raise ValueError(
                f"Invalid order in component '{component}' for magnet '{magnet_name}', must be a positive integer"
            )
        return component[0], order

    def validate_components_and_get_max_order(self, components: list[str], magnet_name : Optional[MAGNET_NAME_TYPE] = None) -> int:
        """
        Validate the components and return the maximum order needed.
        Each component must be in the form 'A1', 'B2', etc.
        """
        max_order = 0
        for component in components:
            _, order = self.validate_one_component(component, magnet_name=magnet_name)
            if max_order < order:
                max_order = order

        return max_order

    def validate_unique_components(self, components: list[str]) -> None:
        found = {}
        for component in components:
            key = self.validate_one_component(component)  # (type, order)
            if key in found:
                raise ValueError(
                    f"Components '{found[key]}' and '{component}' control "
                    "the same multipole; declare it only once."
                )
            found[key] = component


    def add_individually_powered_magnet(self,
                                        sim_index: int,
                                        controlled_components: list[str],
                                        magnet_name: Optional[str] = None,
                                        magnet_length: Optional[float] = None,
                                        to_design: bool = False) -> None:
        """
        Add a magnet with individually powered components.
        Each component must be controlled by a separate control.
        """
        if magnet_name is not None and magnet_name in self.magnets:
            raise ValueError(f"Magnet '{magnet_name}' already exists")

        if magnet_name is None:
            magnet_name = sim_index  # Use sim_index as the default name if not provided

        max_order = self.validate_components_and_get_max_order(components=controlled_components, magnet_name=magnet_name)
        self.validate_unique_components(components=controlled_components)

        # Create a new Magnet instance with the specified components
        magnet = Magnet(name=magnet_name,
                        sim_index=sim_index,
                        max_order=max_order,
                        to_design=to_design,
                        length=magnet_length)
        magnet._parent = self  # Set the parent to the current settings instance

        # check non-zero components that are not controlled and put them in offset_A/B.
        for order in range(max_order+1):
            for component_type in ["A", "B"]:
                comp = f"{component_type}{order+1}"
                if not (comp in controlled_components or f"{comp}L" in controlled_components):
                    value = self._parent.lattice.get_magnet_component(index=sim_index,
                                                                      component_type=component_type,
                                                                      order=order)
                    if value != 0:
                        # found a non-zero component that is not controlled!
                        getattr(magnet, f"offset_{component_type}")[order] = value
                        # this is equivalent to:
                        # magnet.offset_A[order] = value or
                        # magnet.offset_B[order] = value

        self.add_magnet(magnet)

        # Create controls for each component
        for component in controlled_components:
            control_name = f"{magnet.name}/{component}"
            control = Control(name=control_name, setpoint=0.0)

            # attach information which describes what the control is supposed to do 
            # (to be used by tuning algorithms)
            is_integrated = True if component[-1] == 'L' else False
            order = int(component[1:-1]) if is_integrated else int(component[1:])
            control.info = IndivControl(magnet_name=magnet.name, component=component[0],
                                        order=order, is_integrated=is_integrated)

            self.add_control(control)

        # Create links for each component
        for component in controlled_components:
            control_name = f"{magnet.name}/{component}"
            link_name = f"{control_name}->{control_name}"
            is_integrated = True if component[-1] == 'L' else False
            order = int(component[1:-1]) if is_integrated else int(component[1:])
            link = ControlMagnetLink(
                link_name=link_name,
                magnet_name=magnet.name,
                control_name=control_name,
                component=component[0],
                order=order,
                is_integrated=is_integrated
            )
            self.add_link(link)

    def add_magnets_in_series(self,
                              sim_indices: list[int],
                              controlled_components: list[str],
                              category_name: str,
                              magnet_names: Optional[list[str]] = None,
                              magnet_lengths: Optional[list[float]] = None,
                              to_design: bool = False) -> dict[str,list[str]]:
        """
        Add a magnet with individually powered components.
        Each component must be controlled by a separate control.
        """
        if magnet_names is not None:
            for magnet_name in magnet_names:
                if magnet_name in self.magnets:
                    raise ValueError(f"Magnet '{magnet_name}' already exists")
        else:
            magnet_names = list(map(str, sim_indices)) # Use sim_index as the default name if not provided

        if magnet_lengths is None:
            magnet_lengths = [None] * len(magnet_names)

        max_orders = [self.validate_components_and_get_max_order(
            components=controlled_components, magnet_name=magnet_name) for magnet_name in magnet_names]

        self.validate_unique_components(components=controlled_components)
        N_mag = len(sim_indices)
        if len(magnet_names) != N_mag:
            raise ValueError(f"Inconsistent number of magnet_names ({len(magnet_names)}) and indices ({N_mag}).")
        if len(magnet_lengths) != N_mag:
            raise ValueError(f"Inconsistent number of magnet_lengths ({len(max_orders)}) and indices ({N_mag}).")
        if len(max_orders) != N_mag:
            raise ValueError(f"Inconsistent number of max_orders ({len(max_orders)}) and indices ({N_mag}).")
        # Create a new Magnet instance with the specified components for each magnet
        magnets = []
        for i in range(N_mag):
            magnet_name = magnet_names[i]
            sim_index = sim_indices[i]
            max_order = max_orders[i]
            magnet_length = magnet_lengths[i]

            magnet = Magnet(name=magnet_name,
                            sim_index=sim_index,
                            max_order=max_order,
                            to_design=to_design,
                            length=magnet_length)
            magnet._parent = self  # Set the parent to the current settings instance

            # check non-zero components that are not controlled and put them in offset_A/B.
            for order in range(max_order+1):
                for component_type in ["A", "B"]:
                    comp = f"{component_type}{order+1}"
                    if not (comp in controlled_components or f"{comp}L" in controlled_components):
                        value = self._parent.lattice.get_magnet_component(index=sim_index,
                                                                          component_type=component_type,
                                                                          order=order)
                        if value != 0:
                            # found a non-zero component that is not controlled!
                            getattr(magnet, f"offset_{component_type}")[order] = value
                            # this is equivalent to:
                            # magnet.offset_A[order] = value or
                            # magnet.offset_B[order] = value

            self.add_magnet(magnet)
            magnets.append(magnet)

        # Create one control for each component
        for component in controlled_components:
            control_name = f"{category_name}/{component}"
            control = Control(name=control_name, setpoint=0.0)

            # attach information which describes what the control is supposed to do 
            # (to be used by tuning algorithms)
            is_integrated = True if component[-1] == 'L' else False
            order = int(component[1:-1]) if is_integrated else int(component[1:])
            control.info = SeriesControl(magnet_names=magnet_names, component=component[0],
                                        order=order, is_integrated=is_integrated)

            self.add_control(control)

        link_names_by_component = {}
        # Create links for each component
        for component in controlled_components:
            link_names_by_component[component] = []
            control_name = f"{category_name}/{component}"
            for magnet in magnets:
                link_name = f"{control_name}->{magnet.name}/{component}"
                is_integrated = True if component[-1] == 'L' else False
                order = int(component[1:-1]) if is_integrated else int(component[1:])
                link = ControlMagnetLink(
                    link_name=link_name,
                    magnet_name=magnet.name,
                    control_name=control_name,
                    component=component[0],
                    order=order,
                    is_integrated=is_integrated
                )
                self.add_link(link)
                link_names_by_component[component].append(link_name)
        return link_names_by_component


    def add_trim_coils(self, magnet_name: MAGNET_NAME_TYPE,
                       controlled_components: list[str]) -> None:
        """Add individual, additive trim controls to an existing series magnet."""
        self.validate_unique_components(controlled_components)
        magnet = self.magnets[magnet_name]
        for component in controlled_components:
            if f'{magnet_name}/{component}' in self.controls:
                raise ValueError(f"Trim control names collide with existing controls: '{magnet_name}/{component}'.")

        max_order = self.validate_components_and_get_max_order(controlled_components, magnet_name)
        old_order = magnet.max_order
        if max_order > old_order:
            lattice = self._parent.lattice
            lattice.ensure_max_order(magnet.sim_index, max_order, use_design=True)
            magnet.ensure_max_order(max_order)
            # Preserve design strengths exposed by higher-order trims. Trims
            # add to those strengths rather than replacing them.
            for order in range(old_order + 1, max_order + 1):
                for component_type in ('A', 'B'):
                    getattr(magnet, f'offset_{component_type}')[order] = lattice.get_magnet_component(
                        magnet.sim_index, component_type, order)

        for component in controlled_components:
            component_type, order = self.validate_one_component(component)
            control_name = f'{magnet_name}/{component}'
            is_integrated = component.endswith('L')
            control = Control(name=control_name, setpoint=0.0)
            control.info = IndivControl(magnet_name=magnet_name, component=component_type,
                                        order=order + 1, is_integrated=is_integrated,
                                        is_trim_coil=True)
            self.add_control(control)
            self.add_link(ControlMagnetLink(
                link_name=f'{control_name}->{control_name}', magnet_name=magnet_name,
                control_name=control_name, component=component_type, order=order + 1,
                is_integrated=is_integrated,
            ))

    def add_knob(self, knob_name: str, control_names: list, weights: Optional[list[float]] = None) -> None:
        knob = Control(name=knob_name, setpoint=0)
        knob.info = KnobControl(control_names=control_names, weights=weights)

        if weights is None:
            weights = [1]*len(control_names)

        if len(control_names) != len(weights):
            raise Exception('Control names and weights have unequal lengths.')

        self.add_control(knob)
        for control_name, weight in zip(control_names, weights):
            control = self.controls[control_name]
            for link in control._links:
                if type(link.error) is LinearConv:
                    # The original link already contributes the static offset.
                    new_error = LinearConv(factor=weight*link.error.factor, offset=0.0)
                else:
                    raise Exception(f'Unknown error type: {type(link.error).__name__}')

                new_link = ControlMagnetLink(
                    link_name=f"{knob_name}->{link.link_name}",
                    magnet_name=link.magnet_name,
                    control_name=knob_name,
                    component=link.component,
                    order=link.order,
                    error=new_error,
                    is_integrated=link.is_integrated,
                )
                self.add_link(new_link)

        self.connect_links()


    def connect_links(self) -> None:
        # Clear any previous links
        for control in self.controls.values():
            control._links.clear()
        for magnet in self.magnets.values():
            magnet._links.clear()

        # Populate targets and links
        for link in self.links.values():
            self.controls[link.control_name]._links.append(link)
            self.magnets[link.magnet_name]._links.append(link)

    def set(self, control_name: str, setpoint: float, use_design: bool = False) -> None:
        """
        Set the setpoint for a control by its name.
        This will also update the linked magnets' state.
        """
        if use_design: # go do it on the design instead using the same method of the design magnet settings
            self._parent.design_magnet_settings.set(control_name=control_name, setpoint=setpoint)
            return

        if control_name not in self.controls:
            raise ValueError(f"Control '{control_name}' not found")

        control = self.controls[control_name]
        control.check_limits_and_set(setpoint)
        #control.setpoint = setpoint

        # Update the state of the linked magnets
        magnets = set(link.magnet_name for link in control._links)
        for magnet_name in magnets:
            self.magnets[magnet_name].update()

    def get(self, control_name: str, use_design: bool = False) -> float:
        """
        Get the setpoint for a control by its name.
        """
        if use_design: # go do it on the design instead using the same method of the design magnet settings
            return self._parent.design_magnet_settings.get(control_name=control_name)

        if control_name not in self.controls:
            raise ValueError(f"Control '{control_name}' not found")
        return self.controls[control_name].setpoint

    def sendall(self) -> None:
        """
        Send all setpoints to the linked magnets.
        """
        for magnet in self.magnets.values():
            magnet.ensure_max_order(magnet.max_order)
            magnet.update()

    def get_many(self, control_list: list[str], use_design: bool = False) -> dict[str, float]:
        data = {}
        for control_name in control_list:
            data[control_name] = self.get(control_name, use_design=use_design)
        return data

    def set_many(self, data: dict[str, float], use_design: bool = False) -> None:
        for control_name in data.keys():
            self.set(control_name, data[control_name], use_design=use_design)
        return
