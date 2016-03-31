/*
 * File:            SoftmaxFunction.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.vector;

import gov.sandia.cognition.math.matrix.mtj.Vector2;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link SoftmaxFunction}.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class SoftmaxFunctionTest
{
    
    /**
     * Creates a new test.
     */
    public SoftmaxFunctionTest()
    {
    }
    
    /**
     * Test of constructors of class SoftmaxFunction.
     */
    @Test
    public void testConstructors()
    {
        SoftmaxFunction instance = new SoftmaxFunction();
        assertNotNull(instance);
    }

    /**
     * Test of evaluate method, of class SoftmaxFunction.
     */
    @Test
    public void testEvaluate()
    {
        SoftmaxFunction instance = new SoftmaxFunction();
        assertTrue(new Vector2(0.5, 0.5).equals(instance.evaluate(new Vector2(0.0, 0.0)), 0.0));
        assertTrue(new Vector2(0.5, 0.5).equals(instance.evaluate(new Vector2(100.0, 100.0)), 1e-5));
        assertTrue(new Vector2(0.5, 0.5).equals(instance.evaluate(new Vector2(-100.0, -100.0)), 1e-5));
        assertTrue(new Vector2(1.0, 0.0).equals(instance.evaluate(new Vector2(100.0, 1.0)), 1e-5));
        assertTrue(new Vector2(0.0, 1.0).equals(instance.evaluate(new Vector2(1.0, 100.0)), 1e-5));
        assertTrue(new Vector2(0.25, 0.75).equals(instance.evaluate(new Vector2(3.0, 4.1)), 1e-2));
        fail("The test case is a prototype.");
    }

    /**
     * Test of differentiate method, of class SoftmaxFunction.
     */
    @Test
    public void testDifferentiate()
    {
        System.out.println("differentiate");
        SoftmaxFunction instance = new SoftmaxFunction();
        fail("The test case is a prototype.");
    }
    
}
