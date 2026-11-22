import unittest
from maida_calculations import (
    allocate_shared_hours, additional_technicians_required,
    staffing_scenario, capacity_tat_scenario,
)

class CapacityTests(unittest.TestCase):
    def test_shared_pool_is_not_counted_twice(self):
        capacity, allocated = allocate_shared_hours([100, 80, 40], 4, 32.0)
        self.assertEqual(capacity, 128.0)
        self.assertEqual(allocated, [100.0, 28.0, 0.0])
        self.assertEqual(sum(allocated), capacity)

    def test_surplus_and_empty_demand(self):
        self.assertEqual(allocate_shared_hours([10, 20], 4, 32)[1], [10.0, 20.0])
        self.assertEqual(allocate_shared_hours([], 4, 32)[1], [])

    def test_headcount_rounds_total_gap_once(self):
        self.assertEqual(additional_technicians_required(64, 32), 2)
        self.assertEqual(additional_technicians_required(64.1, 32), 3)
        self.assertEqual(additional_technicians_required(0, 32), 0)

    def test_default_staffing_coverage(self):
        result = staffing_scenario([167.4,139.0,122.8,107.5,77.4,66.0],680.1,8,0,32,400,250)
        self.assertEqual(result['Capacity coverage (%)'], 37.6)
        self.assertEqual(result['Uncovered MH'], 424.1)
        self.assertEqual(result['Estimated cost (USD)'], 1250)

    def test_no_affordable_evaluated_option(self):
        options = [staffing_scenario([100],100,0,n,32,400,250) for n in range(5)]
        self.assertFalse(any(r['Estimated cost (USD)'] <= 100 for r in options))

    def test_zero_demand_has_full_coverage(self):
        result = staffing_scenario([],0,0,0,32,400,250)
        self.assertEqual(result['Capacity coverage (%)'],100.0)
        self.assertEqual(result['Estimated cost (USD)'],0)

class TatTests(unittest.TestCase):
    def test_default_and_mitigation(self):
        current = capacity_tat_scenario('Current',8,8,5,680.1,10000)
        mitigation = capacity_tat_scenario('Mitigation',12,8,5,680.1,10000)
        self.assertEqual(current['Illustrative extra days'],6)
        self.assertEqual(mitigation['Illustrative extra days'],3)
        self.assertEqual(current['Hypothetical delay exposure (USD)'],60000)

    def test_zero_capacity_is_undefined_with_demand(self):
        result = capacity_tat_scenario('None',0,8,5,100,10000)
        self.assertIsNone(result['Illustrative extra days'])
        self.assertIsNone(result['Hypothetical delay exposure (USD)'])

    def test_zero_demand_and_exact_window(self):
        for techs, demand in [(0,0),(8,320)]:
            result = capacity_tat_scenario('Covered',techs,8,5,demand,10000)
            self.assertEqual(result['Illustrative extra days'],0)
            self.assertEqual(result['Residual MH'],0)

if __name__ == '__main__':
    unittest.main()
