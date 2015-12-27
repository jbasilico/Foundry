/*
 * File:            SumDifferentiableCostFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.cost;

import gov.sandia.cognition.collection.CollectionUtil;
import gov.sandia.cognition.math.RingAccumulator;
import gov.sandia.cognition.math.matrix.Vector;
import java.util.ArrayList;
import java.util.List;

/**
 * Implements a sum of differentiable cost functions. Given a list of cost
 * functions f_1, f_2, ..., f_n, it calculates
 * 
 *     F(x) = sum_{i=1}%{n} f_n(x)
 * 
 * @param   <EvaluatedType>
 *      The evaluator type to compute cost for.
 * @param   <CostParametersType>
 *      The type of the cost parameters.
 * @param   <CostFunctionType>
 *      The type of cost function to sum together.
 * @author   Justin Basilico
 * @version  3.4.2
 */
public class SumDifferentiableCostFunction<EvaluatedType, CostParametersType, CostFunctionType extends DifferentiableCostFunction<? super EvaluatedType, ? super CostParametersType>>
    extends AbstractCostFunction<EvaluatedType, CostParametersType>
    implements DifferentiableCostFunction<EvaluatedType, CostParametersType>
{

    /** The cost functions in the sum. */
    protected List<CostFunctionType> costFunctions;

    /**
     * Creates a new {@link SumDifferentiableCostFunction} with an empty set of
     * functions.
     */
    public SumDifferentiableCostFunction()
    {
        this(new ArrayList<>());
    }
    
    /**
     * Creates a new {@link SumDifferentiableCostFunction} from the two given
     * cost functions.
     * 
     * @param   first
     *      The first cost function.
     * @param   second 
     *      The second cost function.
     */
    public SumDifferentiableCostFunction(
        final CostFunctionType first,
        final CostFunctionType second)
    {
        this(CollectionUtil.createArrayList(first, second));
    }
    
    /**
     * Creates a new {@link SumDifferentiableCostFunction} from the given cost
     * functions.
     * 
     * @param   costFunctions 
     *      The cost functions to sum.
     */
    public SumDifferentiableCostFunction(
        final List<? extends CostFunctionType> costFunctions)
    {
        super();
        
        this.setCostFunctions(new ArrayList<>(costFunctions));
    }

    @Override
    public double evaluateAsDouble(
        final EvaluatedType target)
    {
        double result = 0.0;
        for (final CostFunctionType costFunction : this.costFunctions)
        {
            result += costFunction.computeCost(target);
        }
        return result;
    }

    @Override
    public double computeCost(
        final EvaluatedType function)
    {
        return this.evaluateAsDouble(function);
    }
    
    @Override
    public Vector computeParameterGradient(
        final EvaluatedType function)
    {
        final RingAccumulator<Vector> result = new RingAccumulator<>();

        for (final CostFunctionType costFunction : this.costFunctions)
        {
            result.accumulate(costFunction.computeParameterGradient(function));
        }

        return result.getSum();
    }

    @Override
    public void setCostParameters(
        final CostParametersType costParameters)
    {
        super.setCostParameters(costParameters);

        if (this.costFunctions != null)
        {
            for (CostFunctionType costFunction : this.costFunctions)
            {
                costFunction.setCostParameters(costParameters);
            }
        }
    }

    /**
     * Gets the cost functions in the sum.
     * 
     * @return 
     *      The cost functions.
     */
    public List<CostFunctionType> getCostFunctions()
    {
        return this.costFunctions;
    }

    /**
     * Sets the cost functions in the sum.
     * 
     * @param   costFunctions 
     *      The cost functions.
     */
    public void setCostFunctions(
        final List<CostFunctionType> costFunctions)
    {
        this.costFunctions = costFunctions;
    }

}
